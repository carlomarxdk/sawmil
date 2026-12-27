import numpy as np
import pytest

from sawmil.bag import Bag
from sawmil.kernels import Linear
from sawmil.nsk import NSK
from sawmil.smil import sMIL


class SampleDependentKernel:
    def fit(self, X):
        if len(X) < 2:
            raise ValueError("At least two samples are required")
        self.samples = X.copy()
        self.scale = np.var(X) + 1.0
        return self

    def __call__(self, X, Y):
        return (X @ Y.T) / self.scale


@pytest.mark.parametrize("estimator", [NSK, sMIL])
def test_callable_kernel_fits_all_training_instances(estimator):
    bags = [
        Bag(X=np.array([[-3.0], [-2.0]]), y=-1),
        Bag(X=np.array([[1.0], [2.0], [4.0]]), y=1),
    ]
    model = estimator(kernel=SampleDependentKernel()).fit(bags)
    fitted = model.bag_kernel.inst_kernel.func
    expected = np.vstack([bag.X for bag in bags])
    np.testing.assert_array_equal(fitted.samples, expected)
    assert fitted.scale == pytest.approx(np.var(expected) + 1.0)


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


@pytest.mark.parametrize("C", [1e-8, 2e-8, 1.0])
def test_smil_intercept_bounds_with_small_caps(monkeypatch, C):
    bags = [
        Bag(X=np.zeros((2, 1)), y=-1),
        Bag(X=np.zeros((1, 1)), y=1),
        Bag(X=np.zeros((10, 1)), y=1),
    ]
    monkeypatch.setattr(
        "sawmil.smil.quadprog",
        lambda H, f, Aeq, beq, lb, ub, verbose: (ub.copy(), None),
    )
    model = sMIL(C=C, scale_C=False).fit(bags)
    assert model.intercept_ == pytest.approx(-0.9)


def test_smil_intercept_detects_free_multipliers_with_small_caps(monkeypatch):
    C = 1e-8
    bags = [
        Bag(X=np.zeros((1, 1)), y=-1),
        Bag(X=np.zeros((10, 1)), y=1),
        Bag(X=np.zeros((1, 1)), y=1),
    ]
    monkeypatch.setattr(
        "sawmil.smil.quadprog",
        lambda H, f, Aeq, beq, lb, ub, verbose: (np.array([C / 2, C / 2, 0.0]), None),
    )
    model = sMIL(C=C, scale_C=False).fit(bags)
    assert model.intercept_ == pytest.approx(-0.9)


def test_smil_intercept_with_differently_scaled_caps(monkeypatch):
    C = 1e-8
    bags = [
        Bag(X=np.zeros((1, 1)), y=-1),
        Bag(X=np.zeros((1, 1)), y=1),
        Bag(X=np.zeros((10, 1)), y=1),
    ]
    monkeypatch.setattr(
        "sawmil.smil.quadprog",
        lambda H, f, Aeq, beq, lb, ub, verbose: (ub.copy(), None),
    )
    model = sMIL(C=C, scale_C=True).fit(bags)
    assert model.intercept_ == pytest.approx(-0.9)
