import numpy as np
import pytest
from sklearn.decomposition import PCA as SkPCA

from src.features.lbp import lbp_basic, lbp_codes, lbp_histogram, LBPExtractor, _build_lut
from src.features.pca import PCA
from src.features.lda import LDA, Fisherfaces
from src.models.knn import KNN
from src.pipeline import FeaturePipeline, STREAMS


def make_faces(n_classes=5, n_per=12, shape=(32, 32), noise=0.15, seed=0):
    """Ảnh giả lập: mỗi 'danh tính' là một texture cố định + nhiễu."""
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
    # tâm = 6; thứ tự: TL=6,T=5,TR=2,R=1,BR=7,B=8,BL=9,L=7 -> bit: 1,0,0,0,1,1,1,1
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
    assert PCA(100).fit(X).components_.shape[0] == 20       # bị chặn bởi min(n, d)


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


def test_fisherfaces_small_sample():
    X, y = make_faces(5, 6, (10, 10))                        # n=30 < d=100
    ff = Fisherfaces().fit(X, y)
    Z = ff.transform(X)
    assert Z.shape == (30, 4) and ff.components_.shape == (4, 100)
    assert (KNN(1).fit(Z, y).predict(Z) == y).all()
    assert ff.fisherfaces((10, 10)).shape == (4, 10, 10)


# ---------------- Pipeline 4 luồng ----------------
@pytest.mark.parametrize("stream", STREAMS)
def test_pipeline_streams_classify(stream):
    X, y = make_faces()
    tr = np.arange(len(y)) % 3 != 0
    pipe = FeaturePipeline(stream, (32, 32), grid=(4, 4), n_pca=20).fit(X[tr], y[tr])
    acc = np.mean(KNN(1).fit(pipe.transform(X[tr]), y[tr]).predict(pipe.transform(X[~tr])) == y[~tr])
    assert acc >= 0.8
