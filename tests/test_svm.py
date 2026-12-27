# tests/test_svm.py

import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import matthews_corrcoef as mcc
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sawmil.bag import Bag
from sawmil.kernels import RBF, Linear, Polynomial, Sigmoid
from sawmil.nsk import NSK
from sawmil.smil import sMIL

# Prefer installed package; fall back to local src/ when running from repo
from sawmil.svm import SVM


class StatefulKernel:
    def fit(self, X):
        self.n_features = X.shape[1]
        return self

    def __call__(self, X, Y):
        assert X.shape[1] == self.n_features
        return X @ Y.T


@pytest.mark.parametrize("estimator", [SVM, NSK, sMIL])
@pytest.mark.parametrize("kernel", ["rbf", RBF()])
def test_kernel_specification_clone_and_refit(estimator, kernel):
    model = estimator(kernel=kernel)
    labels = np.array([-1, 1])

    def fit(d):
        X = np.vstack([-np.ones(d), np.ones(d)])
        if estimator is SVM:
            model.fit(X, labels)
        else:
            model.fit([Bag(X=X[i:i+1], y=labels[i]) for i in range(2)])

    fit(2)
    assert model.get_params()["kernel"] is kernel
    if isinstance(kernel, RBF):
        assert kernel.gamma is None
    cloned = clone(model)
    fit(4)
    fitted_kernel = model._k if estimator is SVM else model.bag_kernel.inst_kernel
    assert fitted_kernel.gamma == pytest.approx(0.25)
    if estimator is SVM:
        cloned.fit(np.array([[-1.0], [1.0]]), labels)
        assert cloned._k.gamma == pytest.approx(1.0)
    else:
        cloned.fit([Bag(X=np.array([[y]]), y=y) for y in labels])
        assert cloned.bag_kernel.inst_kernel.gamma == pytest.approx(1.0)


@pytest.mark.parametrize("estimator", [SVM, NSK, sMIL])
def test_stateful_callable_kernel_is_fitted_and_pickleable(estimator):
    kernel = StatefulKernel()
    model = estimator(kernel=kernel)
    pickle.loads(pickle.dumps(model))
    X = np.array([[-1.0, -2.0], [1.0, 2.0]])
    if estimator is SVM:
        model.fit(X, [-1, 1])
        data = X
    else:
        data = [Bag(X=X[i:i+1], y=y) for i, y in enumerate([-1, 1])]
        model.fit(data)
    restored = pickle.loads(pickle.dumps(model))
    assert np.allclose(restored.decision_function(data), model.decision_function(data))
    assert not hasattr(kernel, "n_features")


@pytest.mark.parametrize("estimator", [SVM, NSK, sMIL])
def test_function_kernel_with_fit_is_rejected_without_mutating_it(estimator):
    def kernel(X, Y):
        return kernel.scale * (X @ Y.T)

    def fit(X):
        kernel.scale = X.shape[1]

    kernel.fit = fit
    X = np.array([[-1.0], [1.0]])
    model = estimator(kernel=kernel)
    with pytest.raises(TypeError, match="Functions with a fit method cannot be cloned"):
        if estimator is SVM:
            model.fit(X, [-1, 1])
        else:
            model.fit([Bag(X=X[i:i+1], y=y) for i, y in enumerate([-1, 1])])
    assert not hasattr(kernel, "scale")


@pytest.mark.parametrize("estimator", [SVM, NSK, sMIL])
def test_function_kernel_without_fit_remains_supported(estimator):
    def kernel(X, Y):
        return X @ Y.T

    X = np.array([[-1.0], [1.0]])
    model = estimator(kernel=kernel)
    if estimator is SVM:
        model.fit(X, [-1, 1])
    else:
        model.fit([Bag(X=X[i:i+1], y=y) for i, y in enumerate([-1, 1])])


def _standardize(X):
    return StandardScaler().fit_transform(X)


def _linear_toy(n_per=25, sep=2.0, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    X_pos = rng.normal(loc=[+sep, +sep], scale=noise, size=(n_per, 2))
    X_neg = rng.normal(loc=[-sep, -sep], scale=noise, size=(n_per, 2))
    X = np.vstack([X_pos, X_neg]).astype(float)
    # Intentionally 0/1 labels (not {-1, +1})
    y = np.hstack([np.ones(n_per), np.zeros(n_per)])
    return _standardize(X), y


def _moons(n=120, noise=0.2, seed=2):
    X, y = make_moons(n_samples=n, noise=noise, random_state=seed)
    return _standardize(X), y


def _make_kernel(name: str, params: dict):
    name = name.lower()
    if name == "linear":
        return Linear()
    if name == "rbf":
        return RBF(gamma=params.get("gamma"))
    if name == "poly" or name == "polynomial":
        return Polynomial(
            degree=params.get("degree", 3),
            gamma=params.get("gamma"),
            coef0=params.get("coef0", 0.0),
        )
    if name == "sigmoid":
        return Sigmoid(
            gamma=params.get("gamma"),
            coef0=params.get("coef0", 0.0),
        )
    raise ValueError(f"Unknown kernel: {name}")


def _mirror_sk_params(kernel_name, params):
    """Build sklearn SVC params parallel to ours."""
    out = dict(C=params.get("C", 1.0), kernel=kernel_name)
    for k in ("gamma", "degree", "coef0"):
        if k in params:
            out[k] = params[k]
    return out


# ----------------- tests -----------------

def test_linear_kernel_matches_sklearn():
    X, y = _linear_toy(n_per=30, sep=2.0, noise=0.1, seed=1)
    C = 1.0

    k = _make_kernel("linear", {})
    ours = SVM(C=C, kernel=k, tol=1e-6, verbose=False).fit(X, y)
    sk = SVC(C=C, kernel="linear").fit(X, y)

    # Accuracy parity on train
    acc_ours = ours.score(X, y)
    acc_sk = sk.score(X, y)
    assert abs(acc_ours - acc_sk) <= 1e-3

    # Decision sign parity (allow a global sign flip)
    df_ours = np.sign(ours.decision_function(X))
    df_sk = np.sign(sk.decision_function(X))
    sign_match = np.mean(df_ours == df_sk)
    sign_mismatch = np.mean(df_ours == -df_sk)
    assert max(sign_match, sign_mismatch) > 0.98

    # Compare w & b (up to sign)
    assert ours.coef_ is not None
    w_ours = ours.coef_.ravel()
    b_ours = float(ours.intercept_)
    w_sk = sk.coef_.ravel()
    b_sk = float(sk.intercept_[0])

    err_same = np.linalg.norm(w_ours - w_sk) + abs(b_ours - b_sk)
    err_flip = np.linalg.norm(w_ours + w_sk) + abs(b_ours + b_sk)
    assert min(err_same, err_flip) < 5e-2

    # Basics
    assert ours.support_vectors_.shape[0] >= 1
    assert ours.alpha_ is not None and ours.alpha_.shape[0] == X.shape[0]
    scores = ours.decision_function(X)
    assert scores.shape == (X.shape[0],)


@pytest.mark.parametrize(
    "kernel_name,params",
    [
        ("rbf",  dict(C=1.0, gamma=0.7)),
        ("poly", dict(C=1.0, degree=3, gamma=0.5, coef0=1.0)),
        # You can add ("sigmoid", dict(C=1.0, gamma=0.7, coef0=0.0)) if desired
    ],
)
def test_kernels_moons_fast(kernel_name, params):
    X, y = _moons(n=120, noise=0.2, seed=2)

    k = _make_kernel(kernel_name, params)
    ours = SVM(kernel=k, tol=1e-6,
               verbose=False, C=params.get("C", 1.0)).fit(X, y)

    sk = SVC(**_mirror_sk_params(kernel_name, params)).fit(X, y)

    # acc_ours = ours.score(X, y)
    # acc_sk   = sk.score(X, y)

    yhat_ours = ours.predict(X)
    yhat_sk = sk.predict(X)

    acc_ours = mcc(y, yhat_ours)
    acc_sk = mcc(y, yhat_sk)
    print(f"Kernel {kernel_name}: acc_ours={acc_ours:.4f}, acc_sk={acc_sk:.4f}")
    # Both should do well; allow some slack vs sklearn due to different solvers
    assert acc_ours >= 0.9
    assert acc_ours >= acc_sk - 0.06


def test_predict_and_score_interfaces():
    X, y = make_blobs(n_samples=80, centers=2, random_state=3, cluster_std=1.1)
    X = _standardize(X)

    k = _make_kernel("rbf", dict(gamma=0.6))
    clf = SVM(C=0.5, kernel=k, tol=1e-6).fit(X, y)

    yhat = clf.predict(X)
    assert yhat.shape == y.shape
    assert 0.0 <= clf.score(X, y) <= 1.0


def test_dual_feasibility_basic():
    X, y = _linear_toy(n_per=20, sep=1.8, noise=0.15, seed=4)
    C = 1.2
    k = _make_kernel("linear", {})
    clf = SVM(C=C, kernel=k, tol=1e-7).fit(X, y)

    alpha = clf.alpha_
    assert alpha is not None
    # Bounds
    assert np.all(alpha >= -1e-8)
    assert np.all(alpha <= C + 1e-8)
    # Equality: y^T alpha = 0 (for mapped {-1,+1} labels)
    y_mapped = clf.y_
    assert y_mapped is not None
    assert abs(float(y_mapped @ alpha)) < 1e-6
