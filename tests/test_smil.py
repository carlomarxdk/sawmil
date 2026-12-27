import numpy as np
import pytest

from sawmil.bag import Bag
from sawmil.kernels import Linear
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
