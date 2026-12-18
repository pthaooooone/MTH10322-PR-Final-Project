"""Unit tests cho KNN va SoftmaxRegression (TV2)."""
import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from src.models.knn import KNN
from src.models.softmax_regression import SoftmaxRegression

# --- TV2: k-NN, Softmax Regression --- (TV3 them test K-Means, GMM ben duoi)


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
    assert KNN(2).fit(X, y).predict(np.array([[0.2]]))[0] == 5   # Hoa 1-1 -> chon lop gan nhat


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


def test_softmax_non_contiguous_labels():
    X, y = blobs()
    y2 = np.array([10, 20, 35])[y]
    m = SoftmaxRegression(lr=0.5, max_epochs=100, batch_size=32).fit(X, y2)
    assert set(m.predict(X)) <= {10, 20, 35} and np.mean(m.predict(X) == y2) > 0.9


def test_softmax_matches_sklearn_logistic_regression():
    from sklearn.linear_model import LogisticRegression
    X, y = blobs(seed=3)
    n, lam = len(X), 1e-2
    ours = SoftmaxRegression(lr=0.5, max_epochs=3000, batch_size=n, lam=lam).fit(X, y)   # full-batch GD
    # Muc tieu tu cai: mean CE + (lam/2)||W||^2  <=>  sklearn: C * sum CE + 0.5||W||^2 voi C = 1 / (n * lam)
    ref = LogisticRegression(C=1.0 / (n * lam), tol=1e-10, max_iter=5000).fit(X, y)
    assert np.allclose(ours.W, ref.coef_.T, atol=2e-2) and np.allclose(ours.b, ref.intercept_, atol=2e-2)
    assert np.mean(ours.predict(X) == ref.predict(X)) > 0.98


def test_knn_parameter_validation():
    for kw in ({"k": 0}, {"k": -1}, {"k": 1.5}, {"k": True}, {"weights": "dist"}, {"metric": "abc"}):
        with pytest.raises(ValueError):
            KNN(**kw)


def test_knn_chi2_rejects_negative_features():
    X, y = blobs()
    with pytest.raises(ValueError):
        KNN(1, "chi2").fit(X, y)                                   # blobs co gia tri am
    m = KNN(1, "chi2").fit(np.abs(X), y)
    with pytest.raises(ValueError):
        m.predict(X)


def test_knn_cosine_non_negative():
    from src.models.knn import _pairwise
    X, _ = blobs()
    assert _pairwise(X + 5, X + 5, "cosine").min() >= 0.0


def test_knn_distance_weights_large_scale():
    X, y = np.array([[0.0], [1e9], [1.1e9], [1.2e9]]), np.array([0, 1, 1, 2])
    # Moi phieu < 1e-8 nen voi atol mac dinh se bi coi nham la hoa; dung atol=0.0 chon dung lop 1
    assert KNN(3, weights="distance").fit(X, y).predict(np.array([[0.45e9]]))[0] == 1


def test_softmax_accepts_lists():
    X, y = blobs()
    m = SoftmaxRegression(max_epochs=2).fit(X.tolist(), y.tolist())
    assert m.predict(X.tolist()).shape == (len(y),)


def test_softmax_standardize_handles_scale_and_constant_features():
    X, y = blobs()
    Xs = np.hstack([X * 1e-3, np.zeros((len(X), 3))])             # Thang rat nho + 3 dac trung hang
    m = SoftmaxRegression(lr=0.5, max_epochs=100, batch_size=32, standardize=True).fit(Xs, y)
    assert np.mean(m.predict(Xs) == y) > 0.9
    Xt = Xs[:5].copy(); Xt[:, -3:] = 0.02                         # Dac trung hang xuat hien o test
    assert np.all(np.isfinite(m._softmax(((Xt - m.mu_) / m.sd_) @ m.W + m.b)))
    assert np.abs((Xt - m.mu_) / m.sd_).max() < 1e3


def test_softmax_standardize_stats_from_train_only():
    X, y = blobs()
    m = SoftmaxRegression(max_epochs=1, standardize=True).fit(X, y)
    assert np.allclose(m.mu_, X.mean(0))
    m.predict(X + 100)                                            # predict khong lam doi mu_ / sd_
    assert np.allclose(m.mu_, X.mean(0))


def test_softmax_parameter_validation():
    for kw in ({"lr": 0}, {"max_epochs": 0}, {"max_epochs": True}, {"batch_size": 0}, {"batch_size": True}, {"lam": -1e-3}):
        with pytest.raises(ValueError):
            SoftmaxRegression(**kw)


def test_models_predict_before_fit_raises():
    X = np.zeros((3, 2))
    with pytest.raises(RuntimeError):
        KNN(1).predict(X)
    with pytest.raises(RuntimeError):
        SoftmaxRegression().predict(X)
