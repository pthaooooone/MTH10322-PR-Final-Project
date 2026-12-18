"""Pipeline 4 luong dac trung va boc mo hinh chong data leakage trong CV (TV2)."""
import numpy as np

from .features.lbp import LBPExtractor
from .features.pca import PCA
from .features.lda import Fisherfaces

STREAMS = ("lbp", "pca", "lda", "lbp+pca")


class FeaturePipeline:
    """Bon luong dac trung cua do an, tuong thich dau vao 2D (n, h*w) va 3D (n, h, w) tu artifacts TV1.

    Moi tham so hoc (PCA/LDA) chi fit tren du lieu truyen vao fit()/fit_transform(),
    nen khi boc trong cross-validation khong gay data leakage tu tap validation.

      'lbp'     : anh -> histogram LBP luoi o
      'pca'     : pixel -> PCA (Eigenfaces)
      'lda'     : pixel -> PCA -> LDA (Fisherfaces)
      'lbp+pca' : anh -> histogram LBP -> PCA
    """

    def __init__(self, stream, img_shape, lbp_method="uniform", grid=(8, 8), n_pca=None, n_lda=None):
        if stream not in STREAMS:
            raise ValueError(f"stream phải thuộc {STREAMS}")
        self.stream = stream
        self.img_shape = tuple(img_shape)
        self.lbp_method = lbp_method
        self.grid = tuple(grid)
        self.n_pca = n_pca
        self.n_lda = n_lda

    def _flat_if_images(self, X):
        X_arr = np.asarray(X)
        h, w = self.img_shape
        if X_arr.ndim == 3 and X_arr.shape[1:] == (h, w):
            return X_arr.reshape(len(X_arr), -1)
        if X_arr.ndim == 2 and X_arr.shape[1] == h * w:
            return X_arr
        raise ValueError(f"X phải có shape (n, {h * w}) hoặc (n, {h}, {w}), nhận {X_arr.shape}")

    def fit_transform(self, X, y=None):
        """Fit va bien doi tap train trong mot luot (chi tinh LBP dung 1 lan)."""
        if "lbp" in self.stream:
            self.lbp_ = LBPExtractor(self.img_shape, self.lbp_method, self.grid)
            X = self.lbp_.transform(X)
        else:
            X = self._flat_if_images(X)
        if self.stream in ("pca", "lbp+pca"):
            self.reducer_ = PCA(self.n_pca)
            return self.reducer_.fit_transform(X)
        if self.stream == "lda":
            self.reducer_ = Fisherfaces(self.n_pca, self.n_lda)
            return self.reducer_.fit_transform(X, y)
        self.reducer_ = None
        return X

    def fit(self, X, y=None):
        if self.stream == "lbp":                       # Khong co tham so hoc -> bo qua buoc tinh LBP du thua
            self.lbp_ = LBPExtractor(self.img_shape, self.lbp_method, self.grid)
            self.reducer_ = None
        else:
            self.fit_transform(X, y)
        return self

    def transform(self, X):
        if not hasattr(self, "reducer_"):
            raise RuntimeError("Cần gọi fit() trước khi transform().")
        if "lbp" in self.stream:
            X = self.lbp_.transform(X)
        else:
            X = self._flat_if_images(X)
        return X if self.reducer_ is None else self.reducer_.transform(X)


class PipelineClassifier:
    """Boc FeaturePipeline + bo phan lop thanh mot mo hinh fit(X, y) / predict(X).

    Dung truc tiep voi evaluation.cross_val_metrics de bao dam PCA/LDA chi fit tren train cua moi fold.
    """

    def __init__(self, make_clf, stream, img_shape, **pipe_kwargs):
        self.make_clf = make_clf
        self.pipe = (stream, img_shape, pipe_kwargs)

    def fit(self, X, y):
        stream, img_shape, kw = self.pipe
        self.pipe_ = FeaturePipeline(stream, img_shape, **kw)
        self.clf_ = self.make_clf().fit(self.pipe_.fit_transform(X, y), y)
        return self

    def predict(self, X):
        if not hasattr(self, "clf_"):
            raise RuntimeError("Cần gọi fit() trước khi predict().")
        return self.clf_.predict(self.pipe_.transform(X))
