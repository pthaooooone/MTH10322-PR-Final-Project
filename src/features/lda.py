import numpy as np

from .pca import PCA


class LDA:
    """
    LDA nhiều lớp: tìm W cực đại tỉ số det(W^T S_b W) / det(W^T S_w W), tức giải bài toán trị riêng
    suy rộng S_b w = lambda S_w w bằng eigen-decomposition:
      1. S_w = U diag(l) U^T  =>  ma trận làm trắng A = U diag(l)^{-1/2}   (A^T S_w A = I)
      2. M = A^T S_b A (đối xứng) = V diag(lambda) V^T
      3. W = A V, lấy k <= K-1 cột ứng với lambda lớn nhất.
    S_w được cộng thêm reg * tr(S_w)/d * I để ổn định số khi suy biến.
    """

    def __init__(self, n_components=None, reg=1e-6):
        self.n_components = n_components
        self.reg = reg

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        n, d = X.shape
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        if K < 2:
            raise ValueError("LDA cần ít nhất 2 lớp")
        nc = self.n_components
        if nc is not None and (isinstance(nc, bool) or not isinstance(nc, (int, np.integer)) or nc < 1):
            raise ValueError(f"n_components phải là số nguyên >= 1, nhận {nc!r}")
        if self.reg < 0:
            raise ValueError("reg phải >= 0")
        self.mean_ = X.mean(axis=0)

        Sw = np.zeros((d, d))
        Sb = np.zeros((d, d))
        for c in self.classes_:
            Xc = X[y == c]
            mu_c = Xc.mean(axis=0)
            D = Xc - mu_c
            Sw += D.T @ D
            m = (mu_c - self.mean_)[:, None]
            Sb += len(Xc) * (m @ m.T)

        Sw += self.reg * max(np.trace(Sw) / d, 1e-12) * np.eye(d)
        l, U = np.linalg.eigh(Sw)
        l = np.maximum(l, 1e-12)                       # sai số dấu phẩy động có thể cho l <= 0
        A = U / np.sqrt(l)                             # chia từng cột u_i cho sqrt(l_i)
        lam, V = np.linalg.eigh(A.T @ Sb @ A)
        order = np.argsort(lam)[::-1]
        lam, V = lam[order], V[:, order]

        k = min(K - 1 if self.n_components is None else self.n_components, K - 1, d)
        W = A @ V[:, :k]                               # giữ thang chuẩn làm trắng W^T S_w W = I

        pivot = np.argmax(np.abs(W), axis=0)           # cố định dấu
        signs = np.sign(W[pivot, np.arange(k)])
        signs[signs == 0] = 1.0
        W *= signs

        self.components_ = W.T                         # (k, d)
        self.eigenvalues_ = lam[:k]                    # tỉ số Fisher theo từng trục
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean_) @ self.components_.T

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


class Fisherfaces:
    """
    Fisherfaces = PCA (n_pca chiều) rồi LDA. Với số mẫu n nhỏ hơn số chiều d, S_w suy biến (hạng <= n - K);
    chiếu PCA xuống n_pca <= n - K chiều trước để S_w khả nghịch.
    Mặc định n_pca = n - K, n_lda = K - 1. n_pca lớn hơn n - K bị chặn về n - K, vì S_w suy biến
    và reg khuếch đại nhiễu trong không gian hạt nhân (trị riêng Fisher vọt lên cỡ 1e6).
    Lưu ý thực hành: khi dùng kết hợp k-NN (không chuẩn hóa từng chiều), tránh để n_pca=None (n - K)
    hoặc quá sát n - K vì phép làm trắng S_w khuếch đại các phương sai nhỏ; nên chọn n_pca vừa phải
    (ví dụ n_pca=100 trên ORL) hoặc dùng bộ phân lớp có chuẩn hóa đặc trưng như SoftmaxRegression.
    """

    def __init__(self, n_pca=None, n_lda=None, reg=1e-6):
        self.n_pca = n_pca
        self.n_lda = n_lda
        self.reg = reg

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        K = len(np.unique(y))
        max_pca = max(n - K, 1)                        # hạng của S_w tối đa n - K
        self.pca_ = PCA(max_pca if self.n_pca is None else self.n_pca).fit(X)
        if len(self.pca_.components_) > max_pca:       # n_pca kiểu int hay float đều bị chặn ở n - K
            for name in ("components_", "explained_variance_", "explained_variance_ratio_"):
                setattr(self.pca_, name, getattr(self.pca_, name)[:max_pca])
        self.lda_ = LDA(self.n_lda, self.reg).fit(self.pca_.transform(X), y)
        # Fisherface trong không gian pixel: w_pixel = w_lda^T P  (k, d)
        self.components_ = self.lda_.components_ @ self.pca_.components_
        return self

    def transform(self, X):
        return self.lda_.transform(self.pca_.transform(X))

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    def fisherfaces(self, img_shape, k=None):
        """Top-k fisherface dạng ảnh (k, h, w) để trực quan hoá."""
        k = len(self.components_) if k is None else min(k, len(self.components_))
        return self.components_[:k].reshape(k, *img_shape)
