"""Kiểm thử K-Means và GMM tự cài (TV3). scikit-learn chỉ dùng để đối chiếu."""
from pathlib import Path

import numpy as np
import pytest
from sklearn.cluster import KMeans as SKKMeans
from sklearn.mixture import GaussianMixture as SKGMM

from src.evaluation import adjusted_rand_index
from src.models.gmm import GMM
from src.models.kmeans import KMeans

def _blobs(k=5, per=40, d=6, spread=0.6, sep=6.0, seed=0):
    rng = np.random.default_rng(seed)
    mus = rng.normal(0, sep, (k, d))
    X = np.vstack([mus[i] + rng.normal(0, spread, (per, d)) for i in range(k)])
    return X, np.repeat(np.arange(k), per)

# ------------------------------------------------------------------ K-Means
@pytest.mark.parametrize("init", ["kmeans++", "random"])
def test_kmeans_matches_sklearn_on_separated_blobs(init):
    X, y = _blobs()
    ours = KMeans(5, init=init, n_init=10, seed=0).fit(X)
    ref = SKKMeans(5, n_init=10, random_state=0).fit(X)
    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=1e-6)
    assert adjusted_rand_index(y, ours.labels_) == pytest.approx(1.0)

def test_kmeans_inertia_equals_sum_of_squared_distances():
    X, _ = _blobs(seed=1)
    m = KMeans(4, seed=0).fit(X)
    manual = ((X - m.cluster_centers_[m.labels_]) ** 2).sum()
    assert m.inertia_ == pytest.approx(manual, rel=1e-9)

def test_kmeans_centers_are_cluster_means():
    X, _ = _blobs(seed=2)
    m = KMeans(5, seed=0).fit(X)
    for j in range(5):
        assert np.allclose(m.cluster_centers_[j], X[m.labels_ == j].mean(0), atol=1e-6)

def test_kmeans_predict_matches_labels_and_is_reproducible():
    X, _ = _blobs(seed=3)
    a = KMeans(5, seed=7).fit(X)
    b = KMeans(5, seed=7).fit(X)
    assert np.array_equal(a.labels_, b.labels_)
    assert np.array_equal(a.predict(X), a.labels_)
    assert a.transform(X).shape == (len(X), 5)

def test_kmeans_more_restarts_never_worse():
    X, _ = _blobs(k=12, per=15, d=4, spread=1.5, sep=2.0, seed=4)
    one = KMeans(12, n_init=1, seed=0).fit(X).inertia_
    many = KMeans(12, n_init=20, seed=0).fit(X).inertia_
    assert many <= one + 1e-9

def test_kmeans_handles_empty_clusters_and_duplicates():
    # chỉ có 3 điểm phân biệt nhưng yêu cầu 5 cụm: không được sinh NaN, nhãn phải hợp lệ
    X = np.repeat(np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 0.0]]), 4, axis=0)
    m = KMeans(5, init="random", n_init=3, seed=0).fit(X)
    assert np.all(np.isfinite(m.cluster_centers_))
    assert m.labels_.min() >= 0 and m.labels_.max() < 5
    assert m.inertia_ == pytest.approx(0.0, abs=1e-9)

def test_kmeans_scale_invariant_stopping():
    X, y = _blobs(seed=5)
    a = KMeans(5, seed=0).fit(X)
    b = KMeans(5, seed=0).fit(X * 1e-4)
    assert adjusted_rand_index(a.labels_, b.labels_) == pytest.approx(1.0)

def test_kmeans_invalid_arguments():
    X, _ = _blobs()
    with pytest.raises(ValueError):
        KMeans(3, init="bogus")
    with pytest.raises(ValueError):
        KMeans(len(X) + 1).fit(X)

# ------------------------------------------------------------------ GMM
@pytest.mark.parametrize("cov_type", ["spherical", "diag"])
def test_gmm_matches_sklearn_loglik_and_bic(cov_type):
    X, y = _blobs(seed=1)
    ours = GMM(5, cov_type, n_init=3, reg=1e-3, relative_reg=False, seed=0).fit(X)
    ref = SKGMM(5, covariance_type=cov_type, n_init=3, reg_covar=1e-3, random_state=0).fit(X)
    assert ours.loglik_ == pytest.approx(ref.score(X) * len(X), rel=1e-4)
    assert ours.bic_ == pytest.approx(ref.bic(X), rel=1e-4)
    assert ours.bic(X) == pytest.approx(ours.bic_, rel=1e-9)
    assert adjusted_rand_index(y, ours.labels_) == pytest.approx(1.0)

def test_gmm_full_covariance_is_valid():
    X, y = _blobs(per=60, d=4, seed=2)
    g = GMM(5, "full", n_init=2, seed=0).fit(X)
    assert g.covariances_.shape == (5, 4, 4)
    for S in g.covariances_:
        assert np.allclose(S, S.T, atol=1e-10)
        assert np.linalg.eigvalsh(S).min() > 0
    assert adjusted_rand_index(y, g.labels_) > 0.95

@pytest.mark.parametrize("cov_type", ["spherical", "diag", "full"])
def test_gmm_responsibilities_and_weights(cov_type):
    X, _ = _blobs(per=50, d=3, seed=3)
    g = GMM(5, cov_type, n_init=1, seed=0).fit(X)
    P = g.predict_proba(X)
    assert P.shape == (len(X), 5)
    assert np.allclose(P.sum(1), 1.0)
    assert np.array_equal(P.argmax(1), g.predict(X))
    assert g.weights_.sum() == pytest.approx(1.0)
    assert np.all(g.weights_ > 0)

def test_gmm_loglik_is_non_decreasing():
    X, _ = _blobs(k=4, per=50, d=5, spread=1.2, sep=2.5, seed=4)
    g = GMM(4, "diag", n_init=1, tol=1e-9, max_iter=60, seed=0).fit(X)
    h = np.array(g.loglik_history_)
    assert np.all(np.diff(h) > -1e-6 * np.abs(h[:-1]))

def test_gmm_bic_selects_true_number_of_components():
    X, _ = _blobs(k=4, per=80, d=5, spread=0.7, sep=5.0, seed=5)
    bics = {K: GMM(K, "diag", n_init=2, seed=0).fit(X).bic_ for K in (1, 2, 4, 8)}
    assert min(bics, key=bics.get) == 4

def test_gmm_regularisation_is_scale_free():
    X, _ = _blobs(seed=6)
    a = GMM(5, "diag", n_init=2, seed=0).fit(X)
    b = GMM(5, "diag", n_init=2, seed=0).fit(X * 1e-3)       # reg tương đối -> cùng phân cụm
    assert adjusted_rand_index(a.labels_, b.labels_) == pytest.approx(1.0)

def test_gmm_handles_more_dimensions_than_samples_per_cluster():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 30))                              # n nhỏ, d lớn: full cov suy biến nếu không có reg
    g = GMM(4, "full", n_init=1, reg=1e-2, seed=0).fit(X)
    assert np.all(np.isfinite(g.means_)) and np.isfinite(g.loglik_)

def test_gmm_invalid_arguments():
    with pytest.raises(ValueError):
        GMM(3, cov_type="tied")
    with pytest.raises(ValueError):
        GMM(100).fit(np.zeros((5, 2)))

# ------------------------------------------------------------------ tích hợp với LBP + PCA của nhóm
def test_clustering_on_sample_faces():
    from src import config
    from src.dataset import load_dataset
    from src.features.lbp import LBPExtractor
    from src.features.pca import PCA
    from src.preprocessing import preprocess_images
    from src.evaluation import purity_score

    root = Path(config.DATA_SAMPLE_DIR)
    if not root.exists():
        pytest.skip("Chưa có data/sample")
    imgs, y = load_dataset(root, auto_download=False)
    X = preprocess_images(imgs, size=config.IMG_SIZE, equalize=True, flatten=False)
    F = np.sqrt(LBPExtractor(config.IMG_SIZE, "uniform", (4, 4)).transform(X))
    Z = PCA(5).fit_transform(F)       # 50 ảnh / 5 người: chỉ ~10 mẫu mỗi cụm nên dùng ít chiều
    k = len(np.unique(y))
    assert purity_score(y, KMeans(k, seed=0).fit(Z).labels_) >= 0.8
    assert purity_score(y, GMM(k, "spherical", seed=0).fit(Z).labels_) >= 0.8