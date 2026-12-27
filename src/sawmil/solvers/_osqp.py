# quadprog_osqp.py
from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
import numpy.typing as npt
from .objective import Objective
import logging
import osqp
import scipy.sparse as sp

log = logging.getLogger("solvers._osqp")


def quadprog_osqp(
    H: npt.NDArray[np.float64],
    f: npt.NDArray[np.float64],
    Aeq: Optional[npt.NDArray[np.float64]],
    beq: Optional[npt.NDArray[np.float64]],
    lb: npt.NDArray[np.float64],
    ub: npt.NDArray[np.float64],
    verbose: bool = False,
) -> Tuple[npt.NDArray[np.float64], "Objective"]:
    """
    Solve a convex quadratic program using the OSQP solver.

    The problem has the form:

        minimize    0.5 * αᵀ H α + fᵀ α
        subject to  Aeq α = beq
                    lb ≤ α ≤ ub

    Retries with different ``rho`` settings if OSQP does not converge.

    Parameters
    ----------
    H : (n, n) ndarray of float
        Hessian matrix for the quadratic term in 0.5 * αᵀ H α.
        For SVM duals, this is typically (y yᵀ) ⊙ K where K is the kernel matrix.
    f : (n,) ndarray of float
        Linear term vector in fᵀ α. For SVMs, usually -1 for each component.
    Aeq : (m, n) ndarray of float, optional
        Equality constraint matrix, e.g. yᵀ for the SVM bias constraint.
    beq : (m,) ndarray of float, optional
        Right-hand side of the equality constraint, usually 0.
    lb : (n,) ndarray of float
        Lower bounds on the variables. For standard SVM duals, usually all zeros.
    ub : (n,) ndarray of float
        Upper bounds on the variables. For soft-margin SVM duals, usually all entries equal to C.
    verbose : bool, default=False
        If True, print solver logs.

    Returns
    -------
    x : (n,) ndarray of float
        Optimal solution vector α*.
    objective : Objective
        Object containing the quadratic and linear parts of the optimum value.

    Raises
    ------
    RuntimeError
        If OSQP terminates with a status other than solved or solved_inaccurate.
    """
    n = H.shape[0]

    blocks, l_list, u_list = [], [], []
    if Aeq is not None:  # equalities as Aeq x in [beq, beq]
        blocks.append(sp.csc_matrix(Aeq))
        l_list.append(beq)  # type: ignore[arg-type]
        u_list.append(beq)  # type: ignore[arg-type]
    blocks.append(sp.eye(n, format="csc"))  # bounds: I x in [lb, ub]
    l_list.append(lb)
    u_list.append(ub)

    P, A = sp.csc_matrix(H), sp.vstack(blocks, format="csc")
    l_vec, u_vec = np.concatenate(l_list), np.concatenate(u_list)

    # No single rho works for every dual: adaptive rho stalls on some dense
    # problems, fixed rho on low-rank ones. Fall back through a short ladder.
    configs = [{}] + [dict(rho=r, adaptive_rho=False) for r in (10.0, 1.0, 0.1)]
    best = None
    for cfg in configs:
        prob = osqp.OSQP()
        prob.setup(P=P, q=f, A=A, l=l_vec, u=u_vec, verbose=verbose,
                   polishing=True, eps_abs=1e-8, eps_rel=1e-8, max_iter=20000, **cfg)
        res = prob.solve(raise_error=False)
        if res.info.status_val == 1:  # solved
            best = res
            break
        if res.info.status_val == 2 and best is None:  # solved_inaccurate
            best = res
    if best is None:
        raise RuntimeError(f"OSQP failed: {res.info.status}")
    if best.info.status_val == 2:
        log.warning("OSQP returned an inaccurate solution")
    res = best

    x = np.asarray(res.x, dtype=float)
    return x, Objective(float(0.5 * x @ (H @ x)), float(f @ x))
