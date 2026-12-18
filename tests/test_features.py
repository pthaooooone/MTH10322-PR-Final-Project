"""Unit tests cho LBP, PCA, LDA, Fisherfaces va FeaturePipeline (TV2)."""
import numpy as np
import pytest
from sklearn.decomposition import PCA as SkPCA

from src.features.lbp import lbp_basic, lbp_codes, lbp_histogram, LBPExtractor, _build_lut
from src.features.pca import PCA
from src.features.lda import LDA, Fisherfaces
from src.models.knn import KNN
from src.pipeline import FeaturePipeline, STREAMS


def make_faces(n_classes=5, n_per=12, shape=(32, 32), noise=0.15, seed=0):
    """Tao anh gia lap: moi danh tinh la mot texture co dinh + nhieu."""
    rng = np.random.default_rng(seed)
    bases = rng.random((n_classes, *shape))
    X = np.concatenate([np.clip(b + noise * rng.standard_normal((n_per, *shape)), 0, 1) for b in bases])
    y = np.repeat(np.arange(n_classes), n_per)
    return X.reshape(len(X), -1), y


# ---------------- LBP ----------------
def test_lbp_known_patch():
    img = np.array([[6, 5, 2],
                    [7, 6, 1],
                    [9, 8, 7]], dtype=float)
    # Tam = 6; thu tu bit: TL=6, T=5, TR=2, R=1, BR=7, B=8, BL=9, L=7 -> 1,0,0,0,1,1,1,1
    expected = 1 + 16 + 32 + 64 + 128
    assert lbp_basic(img)[0, 0] == expected


def test_lbp_constant_image_is_255():
    assert np.all(lbp_basic(np.full((6, 7), 0.3)) == 255)


def test_lbp_monotonic_gray_invariance():
    img = np.random.default_rng(1).random((20, 20))
    assert np.array_equal(lbp_basic(img), lbp_basic(2.5 * img + 0.1))


@pytest.mark.parametrize("method,n_bins", [("basic", 256), ("uniform", 59), ("ri", 36), ("riu2", 10)])
def test_lbp_bins(method, n_bins):
    lut, nb = _build_lut(method)
    assert nb == n_bins and lut.min() == 0 and lut.max() == n_bins - 1 and len(np.unique(lut)) == n_bins


def test_uniform_lut_semantics():
    lut, _ = _build_lut("uniform")
    assert lut[0b00000000] != 58 and lut[0b11111111] != 58 and lut[0b00001111] != 58
    assert lut[0b00000101] == 58 and lut[0b01010101] == 58


def test_ri_rotation_invariance():
    lut, _ = _build_lut("ri")
    v = 0b00110101
    rot = [((v << r) | (v >> (8 - r))) & 0xFF for r in range(8)]
    assert len({lut[x] for x in rot}) == 1


def test_lbp_histogram_cells():
    codes, nb = lbp_codes(np.random.default_rng(2).random((34, 34)), "uniform")
    f = lbp_histogram(codes, nb, grid=(4, 4))
    assert f.shape == (4 * 4 * 59,)
    assert np.allclose(f.reshape(16, 59).sum(1), 1.0)


def test_lbp_extractor_shapes():
    X, _ = make_faces(2, 3)
    ext = LBPExtractor((32, 32), "uniform", (4, 4))
    F = ext.transform(X)
    assert F.shape == (6, ext.n_features)
    assert np.allclose(F, ext.transform(X.reshape(-1, 32, 32)))


def test_lbp_validation():
    with pytest.raises(ValueError):
        lbp_basic(np.zeros((2, 5)))
    with pytest.raises(ValueError):
        LBPExtractor((32, 32), grid=(0, 4))
    with pytest.raises(ValueError):
        LBPExtractor((32, 32), grid=(4, 4)).transform(np.zeros((2, 100)))


# ---------------- PCA ----------------
def test_pca_matches_sklearn():
    X = np.random.default_rng(3).standard_normal((60, 10)) @ np.random.default_rng(4).standard_normal((10, 10))
    ours, ref = PCA(5).fit(X), SkPCA(5).fit(X)
    assert np.allclose(ours.explained_variance_, ref.explained_variance_)
    assert np.allclose(np.abs(ours.components_), np.abs(ref.components_), atol=1e-8)


def test_pca_orthonormal_and_reconstruction():
    X = np.random.default_rng(5).standard_normal((30, 8))
    p = PCA().fit(X)
    assert np.allclose(p.components_ @ p.components_.T, np.eye(len(p.components_)), atol=1e-10)
    assert np.allclose(p.inverse_transform(p.transform(X)), X)


def test_pca_variance_ratio_option_and_small_n():
    X = np.random.default_rng(6).standard_normal((20, 50))   # n < d
    p = PCA(0.9).fit(X)
    assert p.explained_variance_ratio_.sum() >= 0.9
    assert PCA(100).fit(X).components_.shape[0] == 19        # Hang sau khi tru trung binh <= n - 1


def test_pca_constant_matrix_consistent_dual_and_primal():
    p_dual = PCA(5).fit(np.ones((5, 20)))
    p_primal = PCA(5).fit(np.ones((20, 5)))
    assert p_dual.components_.shape == (1, 20)
    assert p_primal.components_.shape == (1, 5)
    assert np.allclose(p_dual.components_ @ p_dual.components_.T, np.eye(1))
    assert np.allclose(p_primal.components_ @ p_primal.components_.T, np.eye(1))


# ---------------- LDA / Fisherfaces ----------------
def test_lda_generalized_eigen_equation():
    rng = np.random.default_rng(7)
    X = np.concatenate([rng.standard_normal((40, 5)) + m for m in ([0] * 5, [3, 0, 0, 0, 0], [0, 3, 1, 0, 0])])
    y = np.repeat([0, 1, 2], 40)
    lda = LDA(reg=0).fit(X, y)
    mu = X.mean(0)
    Sw = sum((X[y == c] - X[y == c].mean(0)).T @ (X[y == c] - X[y == c].mean(0)) for c in range(3))
    Sb = sum(40 * np.outer(X[y == c].mean(0) - mu, X[y == c].mean(0) - mu) for c in range(3))
    assert lda.components_.shape == (2, 5)
    for w, lam in zip(lda.components_, lda.eigenvalues_):
        assert np.allclose(Sb @ w, lam * (Sw @ w), atol=1e-8)
    assert lda.eigenvalues_[0] >= lda.eigenvalues_[1] > 0


def test_lda_within_class_whitening():
    rng = np.random.default_rng(8)
    X = np.concatenate([rng.standard_normal((40, 5)) + m for m in ([0] * 5, [3, 0, 0, 0, 0], [0, 3, 1, 0, 0])])
    y = np.repeat([0, 1, 2], 40)
    lda = LDA(reg=0).fit(X, y)
    Sw = sum((X[y == c] - X[y == c].mean(0)).T @ (X[y == c] - X[y == c].mean(0)) for c in range(3))
    W = lda.components_.T
    # Bao toan hinh hoc whitening: W^T S_w W = I_k
    assert np.allclose(W.T @ Sw @ W, np.eye(2), atol=1e-8)


def test_fisherfaces_small_sample():
    X, y = make_faces(5, 6, (10, 10))                        # n=30 < d=100
    ff = Fisherfaces().fit(X, y)
    Z = ff.transform(X)
    assert Z.shape == (30, 4) and ff.components_.shape == (4, 100)
    assert (KNN(1).fit(Z, y).predict(Z) == y).all()
    assert ff.fisherfaces((10, 10)).shape == (4, 10, 10)


def test_fisherfaces_visualization_unit_norm():
    X, y = make_faces(4, 6, (8, 8))
    ff = Fisherfaces().fit(X, y)
    vis = ff.fisherfaces((8, 8)).reshape(3, -1)
    assert np.allclose(np.linalg.norm(vis, axis=1), 1.0, atol=1e-10)


# ---------------- Pipeline 4 luong ----------------
@pytest.mark.parametrize("stream", STREAMS)
def test_pipeline_streams_classify(stream):
    X, y = make_faces()
    tr = np.arange(len(y)) % 3 != 0
    pipe = FeaturePipeline(stream, (32, 32), grid=(4, 4), n_pca=20).fit(X[tr], y[tr])
    acc = np.mean(KNN(1).fit(pipe.transform(X[tr]), y[tr]).predict(pipe.transform(X[~tr])) == y[~tr])
    assert acc >= 0.8


# ---------------- Doi chieu scikit-learn, dual PCA, do ben so ----------------
def test_pca_dual_matches_primal_and_sklearn():
    X = np.random.default_rng(11).standard_normal((30, 200))          # d > n -> dung dual trick
    ours, ref = PCA(10).fit(X), SkPCA(10, svd_solver="full").fit(X)
    assert np.allclose(ours.explained_variance_, ref.explained_variance_)
    assert np.allclose(np.abs(ours.components_), np.abs(ref.components_), atol=1e-8)
    assert np.allclose(ours.components_ @ ours.components_.T, np.eye(10), atol=1e-10)


def test_lda_matches_sklearn_eigen_solver():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SkLDA
    rng = np.random.default_rng(12)
    X = np.concatenate([rng.standard_normal((50, 6)) + m for m in (np.zeros(6), [3, 0, 0, 0, 0, 0], [0, 3, 1, 0, 0, 0])])
    y = np.repeat([0, 1, 2], 50)
    ours = LDA(reg=0).fit(X, y)
    ref = SkLDA(solver="eigen", n_components=2).fit(X, y)
    # explained_variance_ratio_ cua sklearn bang tri rieng Fisher da chuan hoa
    assert np.allclose(ours.eigenvalues_ / ours.eigenvalues_.sum(), ref.explained_variance_ratio_[:2], atol=1e-8)
    # Cung khong gian con: chuan hoa L2 khi so huong truc
    w_ours = ours.components_.T / np.linalg.norm(ours.components_.T, axis=0)
    w_ref = ref.scalings_[:, :2] / np.linalg.norm(ref.scalings_[:, :2], axis=0)
    assert np.allclose(np.abs(np.sum(w_ours * w_ref, axis=0)), 1.0, atol=1e-6)


def test_lda_degenerate_inputs_do_not_crash():
    Z = LDA().fit(np.ones((6, 4)), np.array([0, 0, 0, 1, 1, 1])).transform(np.ones((2, 4)))
    assert np.all(np.isfinite(Z))


def test_fisherfaces_clamps_n_pca():
    X, y = make_faces(5, 6, (10, 10))                                  # n=30, K=5 -> n-K=25
    ff = Fisherfaces(n_pca=29).fit(X, y)
    assert ff.pca_.components_.shape[0] == 25
    assert np.allclose(ff.lda_.eigenvalues_, Fisherfaces(n_pca=25).fit(X, y).lda_.eigenvalues_)


def test_lbp_pipeline_computes_lbp_once(monkeypatch):
    import src.features.lbp as lbp_mod
    calls = []
    orig = lbp_mod.LBPExtractor.transform
    monkeypatch.setattr(lbp_mod.LBPExtractor, "transform", lambda self, X: calls.append(1) or orig(self, X))
    X, y = make_faces(3, 4)
    FeaturePipeline("lbp+pca", (32, 32), grid=(2, 2), n_pca=5).fit_transform(X, y)
    assert len(calls) == 1


def test_pca_component_count_convention():
    rng = np.random.default_rng(20)
    for n, d in [(20, 50), (50, 20), (20, 20)]:
        assert PCA().fit(rng.random((n, d))).components_.shape[0] == min(n - 1, d)


def test_pca_n_components_validation():
    X = np.random.default_rng(21).random((30, 12))
    assert PCA(1.0).fit(X).components_.shape[0] == 12            # float 1.0 = 100% phuong sai
    assert PCA(1).fit(X).components_.shape[0] == 1                # int 1 = 1 chieu
    for bad in (0, -1, -0.5, 1.5):
        with pytest.raises(ValueError):
            PCA(bad).fit(X)


def test_eigenfaces_and_fisherfaces_k_clamped():
    X, y = make_faces(3, 6, (8, 8))
    assert PCA(5).fit(X).eigenfaces((8, 8), k=16).shape == (5, 8, 8)
    assert Fisherfaces().fit(X, y).fisherfaces((8, 8), k=16).shape == (2, 8, 8)


def test_fisherfaces_float_n_pca_clamped():
    X, y = make_faces(5, 6, (10, 10))
    ff = Fisherfaces(n_pca=0.999).fit(X, y)
    assert ff.pca_.components_.shape[0] <= 25


def test_lda_parameter_validation():
    X, y = make_faces(3, 6, (6, 6))
    with pytest.raises(ValueError):
        LDA(n_components=0).fit(X, y)
    with pytest.raises(ValueError):
        LDA().fit(X, np.zeros(len(y), dtype=int))


def test_lbp_lut_is_read_only():
    assert not _build_lut("uniform")[0].flags.writeable


def test_lbp_stream_fit_does_not_compute_lbp(monkeypatch):
    import src.features.lbp as lbp_mod
    calls = []
    orig = lbp_mod.LBPExtractor.transform
    monkeypatch.setattr(lbp_mod.LBPExtractor, "transform", lambda self, X: calls.append(1) or orig(self, X))
    X, y = make_faces(3, 4)
    pipe = FeaturePipeline("lbp", (32, 32), grid=(2, 2)).fit(X, y)
    assert calls == [] and pipe.transform(X).shape[0] == len(y)


def test_fisherfaces_variance_arrays_clamped_together():
    X, y = make_faces(5, 6, (10, 10))
    ff = Fisherfaces(n_pca=29).fit(X, y)
    assert len(ff.pca_.components_) == len(ff.pca_.explained_variance_) == len(ff.pca_.explained_variance_ratio_) == 25


@pytest.mark.parametrize("stream", STREAMS)
def test_pipeline_accepts_3d_input(stream):
    X, y = make_faces(3, 8)
    pipe = FeaturePipeline(stream, (32, 32), grid=(2, 2), n_pca=10).fit(X, y)
    Z2 = pipe.transform(X)
    Z3 = pipe.transform(X.reshape(-1, 32, 32))
    assert np.allclose(Z2, Z3)
    assert np.allclose(FeaturePipeline(stream, (32, 32), grid=(2, 2), n_pca=10).fit_transform(X.reshape(-1, 32, 32), y), Z2)


def test_lda_rejects_non_integer_components_and_negative_reg():
    X, y = make_faces(3, 6, (6, 6))
    for kw in ({"n_components": 1.5}, {"n_components": True}, {"reg": -1.0}):
        with pytest.raises(ValueError):
            LDA(**kw).fit(X, y)


def test_transform_before_fit_raises():
    X, _ = make_faces(2, 4, (8, 8))
    for obj in (PCA(), LDA(), Fisherfaces(), FeaturePipeline("pca", (8, 8))):
        with pytest.raises(RuntimeError):
            obj.transform(X)
