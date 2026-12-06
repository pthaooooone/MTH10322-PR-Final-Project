import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from src.models.knn import KNN
from src.models.softmax_regression import SoftmaxRegression

# --- TV2: k-NN, Softmax Regression --- (TV3 thêm test K-Means, GMM bên dưới)


def blobs(n=40, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [4, 0], [0, 4]], dtype=float)
    X = np.concatenate([c + rng.standard_normal((n, 2)) for c in centers])
    return X, np.repeat([0, 1, 2], n)


@pytest.mark.parametrize("k", [1, 3, 5])
def test_knn_matches_sklearn(k):
    X, y = blobs()
    Xt = np.random.default_rng(9).uniform(-2, 6, (50, 2))
    ours = KNN(k).fit(X, y).predict(Xt)
    ref = KNeighborsClassifier(k).fit(X, y).predict(Xt)
    assert np.array_equal(ours, ref)


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine", "chi2"])
def test_knn_1nn_memorizes_train(metric):
    X, y = blobs()
    X = np.abs(X) + 0.1
    assert np.array_equal(KNN(1, metric).fit(X, y).predict(X), y)


def test_knn_chi2_value():
    from src.models.knn import _pairwise
    a, b = np.array([[0.2, 0.8]]), np.array([[0.5, 0.5]])
    expected = 0.5 * ((0.3 ** 2) / 0.7 + (0.3 ** 2) / 1.3)
    assert np.isclose(_pairwise(a, b, "chi2")[0, 0], expected)


def test_knn_tie_breaks_by_nearest():
    X = np.array([[0.0], [1.0]])
    y = np.array([5, 7])
    assert KNN(2).fit(X, y).predict(np.array([[0.2]]))[0] == 5   # hoà 1-1 -> lớp gần hơn


def test_softmax_gradient_check():
    rng = np.random.default_rng(1)
    X, y = rng.standard_normal((12, 4)), rng.integers(0, 3, 12)
    m = SoftmaxRegression(lam=1e-2)
    m.W, m.b = rng.standard_normal((4, 3)) * 0.1, rng.standard_normal(3) * 0.1
    _, gW, gb = m._loss_and_grad(X, y)
    eps = 1e-6
    for arr, g in ((m.W, gW), (m.b, gb)):
        for idx in np.ndindex(arr.shape):
            old = arr[idx]
            arr[idx] = old + eps; lp = m._loss_and_grad(X, y)[0]
            arr[idx] = old - eps; lm = m._loss_and_grad(X, y)[0]
            arr[idx] = old
            assert abs((lp - lm) / (2 * eps) - g[idx]) < 1e-6


def test_softmax_learns_blobs():
    X, y = blobs()
    m = SoftmaxRegression(lr=0.5, max_epochs=100, batch_size=32).fit(X, y)
    assert np.mean(m.predict(X) == y) > 0.9
    assert m.loss_history[-1] < m.loss_history[0]
