import numpy as np

from .features.lbp import LBPExtractor
from .features.pca import PCA
from .features.lda import Fisherfaces

STREAMS = ("lbp", "pca", "lda", "lbp+pca")


class FeaturePipeline:
    """
    Bốn luồng đặc trưng của bài toán 1. Mọi tham số học (PCA/LDA) chỉ fit trên dữ liệu đưa vào `fit`,
    nên trong cross-validation chỉ cần gọi fit trên train của từng fold (không rò rỉ).

      'lbp'     : ảnh -> histogram LBP lưới ô
      'pca'     : pixel -> PCA (Eigenfaces)
      'lda'     : pixel -> PCA -> LDA (Fisherfaces)
      'lbp+pca' : ảnh -> histogram LBP -> PCA

    n_pca: số chiều PCA (luồng 'pca', 'lbp+pca', và bước PCA trong 'lda'); n_lda: số chiều LDA.
    """

    def __init__(self, stream, img_shape, lbp_method="uniform", grid=(8, 8), n_pca=None, n_lda=None):
        if stream not in STREAMS:
            raise ValueError(f"stream phải thuộc {STREAMS}")
        self.stream = stream
        self.img_shape = img_shape
        self.lbp_method = lbp_method
        self.grid = grid
        self.n_pca = n_pca
        self.n_lda = n_lda

    @staticmethod
    def _flat_if_images(X):
        X = np.asarray(X)
        return X.reshape(len(X), -1) if X.ndim == 3 else X   # (n, h, w) -> (n, h*w) cho luồng pca/lda

    def fit_transform(self, X, y=None):
        """Fit và biến đổi tập train trong một lượt (LBP chỉ tính một lần). X: (n, h*w) hoặc (n, h, w)."""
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
        if self.stream == "lbp":                       # không có tham số học: khỏi tính LBP
            self.lbp_ = LBPExtractor(self.img_shape, self.lbp_method, self.grid)
            self.reducer_ = None
        else:
            self.fit_transform(X, y)                   # với train nên gọi thẳng fit_transform
        return self

    def transform(self, X):
        if "lbp" in self.stream:
            X = self.lbp_.transform(X)
        else:
            X = self._flat_if_images(X)
        return X if self.reducer_ is None else self.reducer_.transform(X)


class PipelineClassifier:
    """
    Bọc FeaturePipeline + bộ phân lớp thành một mô hình fit(X, y) / predict(X), dùng trực tiếp với
    evaluation.cross_val_metrics. Mỗi lần fit đều học lại PCA/LDA chỉ trên phần train của fold.

    make_clf: hàm không đối số trả về bộ phân lớp mới (KNN, SoftmaxRegression, ...).
    Ví dụ: lambda: PipelineClassifier(lambda: KNN(1, "chi2"), "lbp", config.IMG_SIZE)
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
        return self.clf_.predict(self.pipe_.transform(X))
