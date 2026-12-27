import numpy as np

from sawmil.bag import Bag
from sawmil.sawmil import sAwMIL


def _bags(rng, n_per_class):
    out = []
    for y in (1.0, 0.0):
        for _ in range(n_per_class):
            X = rng.normal(-1, 1, (8, 4))
            m = np.zeros(8)
            if y > 0:  # two planted positive instances, flagged by the mask
                X[:2] += 3
                m[:2] = 1
            out.append(Bag(X=X, y=y, intra_bag_mask=m))
    return out


def test_sawmil_default_kernel_end_to_end():
    rng = np.random.default_rng(0)
    train, test = _bags(rng, 30), _bags(rng, 30)
    clf = sAwMIL(C=1.0, eta=0.25).fit(train)  # default (string) kernel
    assert clf.score(test, None) > 0.9


def test_sawmil_is_sklearn_clonable():
    from sklearn.base import clone
    est = sAwMIL(C=2.0, eta=0.3)
    assert set(est.get_params()) == {
        "C", "kernel", "normalizer", "p", "scale_C", "tol", "verbose", "eta", "min_pos_ratio"}
    assert clone(est).get_params() == est.get_params()
