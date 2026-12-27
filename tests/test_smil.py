import numpy as np
import pytest

from sawmil.bag import Bag
from sawmil.kernels import Linear
from sawmil.nsk import NSK
from sawmil.smil import sMIL


def test_smil_linear_margins_match_paper_constraints():
    rng = np.random.default_rng(0)
    neg = [Bag(X=rng.normal(-1, 1, (5, 3)), y=-1.0) for _ in range(6)]
    pos = [Bag(X=np.vstack([rng.normal(1.5, 1, (1, 3)), rng.normal(-1, 1, (4, 3))]), y=1.0)
           for _ in range(6)]
    m = sMIL(C=1.0, kernel=Linear(), normalizer="none").fit(neg + pos)

    # free support bags must sit exactly at (2-|B|)/|B| (A14), not at 1
    scores = np.array([b.X.mean(0) @ m.coef_ + m.intercept_ for b in pos])
    target = (2 - 5) / 5
    assert np.any(np.isclose(scores, target, atol=1e-3))


@pytest.mark.parametrize("estimator", [NSK, sMIL])
def test_average_linear_predictions_match_kernel(estimator):
    bags = [
        Bag(X=np.array([[-2.0], [-1.0]]), y=-1),
        Bag(X=np.array([[-1.0]]), y=-1),
        Bag(X=np.array([[1.0], [2.0], [3.0]]), y=1),
        Bag(X=np.array([[2.0], [4.0]]), y=1),
    ]
    model = estimator(kernel="linear", normalizer="average").fit(bags)
    test = [Bag(X=np.array([[0.5], [1.5], [2.5], [3.5]]), y=1)]
    for data in (bags, test):
        dual = (model.alpha_ * model.y_) @ model.bag_kernel(model.bags_, data)
        assert np.allclose(model.decision_function(data), dual + model.intercept_)


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
def test_smil_intercept_uses_bounds_when_no_multipliers_are_free(kernel):
    bags = [
        Bag(X=np.zeros((1, 1)), y=-1),
        Bag(X=np.zeros((2, 1)), y=1),
        Bag(X=np.zeros((10, 1)), y=1),
    ]
    model = sMIL(kernel=kernel).fit(bags)
    assert -1.0 - 1e-5 <= model.intercept_ <= -0.8 + 1e-5
    assert np.allclose(model.decision_function(bags), model.intercept_, atol=1e-5)
