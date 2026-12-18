"""Giam chieu co giam sat LDA va Fisherfaces tu cai dat bang NumPy (TV2)."""
import numpy as np

from .pca import PCA


class LDA:
    """LDA nhieu lop giai bai toan tri rieng suy rong S_b w = lambda S_w w bang whitening S_w:
      1. S_w = U diag(l) U^T  =>  ma tran whitening A = U diag(l)^{-1/2}  (A^T S_w A = I)
      2. M = A^T S_b A (doi xung) = V diag(lambda) V^T
      3. W = A V, lay k <= K - 1 cot ung voi lambda lon nhat.

    Luu y: khong chuan hoa L2 lai cac cot cua W sau buoc W = A V de bao toan hinh hoc
    whitening W^T S_w W = I_k (khop khoang cach Euclidean trong LDA va scikit-learn).
    S_w duoc cong reg * tr(S_w)/d * I de on dinh so khi suy bien.
    """

    def __init__(self, n_components=None, reg=1e-6):
        self.n_components = n_components
        self.reg = reg

    def _check_fitted(self):
        if not hasattr(self, "components_"):
            raise RuntimeError("Cần gọi fit() trước khi sử dụng LDA.")

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0] or X.shape[0] == 0:
            raise ValueError("X phải là mảng 2D, y là mảng 1D cùng số mẫu > 0.")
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

        Sw = np.zeros((d, d), dtype=np.float64)
        Sb = np.zeros((d, d), dtype=np.float64)
        for c in self.classes_:
            Xc = X[y == c]
            mu_c = Xc.mean(axis=0)
            D = Xc - mu_c
            Sw += D.T @ D
            m = (mu_c - self.mean_)[:, None]
            Sb += len(Xc) * (m @ m.T)

        Sw += self.reg * max(np.trace(Sw) / d, 1e-12) * np.eye(d)
        Sw = 0.5 * (Sw + Sw.T)
        l, U = np.linalg.eigh(Sw)
        l = np.maximum(l, 1e-12)                       # Chan duoi tranh chia 0 do sai so dau phay dong
        A = U / np.sqrt(l)
        M = A.T @ Sb @ A
        M = 0.5 * (M + M.T)
        lam, V = np.linalg.eigh(M)
        order = np.argsort(lam)[::-1]
        lam, V = lam[order], V[:, order]

        k = min(K - 1 if self.n_components is None else self.n_components, K - 1, d)
        W = A @ V[:, :k]                               # Giu thang whitening W^T S_w W = I_k

        pivot = np.argmax(np.abs(W), axis=0)           # Co dinh dau cot de ket qua tai lap duoc
        signs = np.sign(W[pivot, np.arange(k)])
        signs[signs == 0] = 1.0
        W *= signs

        self.components_ = W.T                         # (k, d)
        self.eigenvalues_ = lam[:k]                    # Tri rieng Fisher theo tung truc
        return self

    def transform(self, X):
        self._check_fitted()
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.mean_.shape[0]:
            raise ValueError(f"X phải có shape (n, {self.mean_.shape[0]}), nhận {X_arr.shape}")
        return (X_arr - self.mean_) @ self.components_.T

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


class Fisherfaces:
    """Fisherfaces = PCA (n_pca chieu) -> LDA (n_lda chieu).

    Khi d > n, S_w suy bien (hang <= n - K) nen phai chieu PCA xuong n_pca <= n - K truoc.
    Neu n_pca > n - K se tu dong bi chan ve n - K vi trong khong gian hat nhan cua S_w,
    regularization se khuech dai nhieu lam tri rieng Fisher tang dot bien.
    """

    def __init__(self, n_pca=None, n_lda=None, reg=1e-6):
        self.n_pca = n_pca
        self.n_lda = n_lda
        self.reg = reg

    def _check_fitted(self):
        if not hasattr(self, "components_"):
            raise RuntimeError("Cần gọi fit() trước khi sử dụng Fisherfaces.")

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0] or X.shape[0] == 0:
            raise ValueError("X phải là mảng 2D, y là mảng 1D cùng số mẫu > 0.")
        n = X.shape[0]
        K = len(np.unique(y))
        max_pca = max(n - K, 1)                        # Hang cua S_w khong vuot qua n - K
        self.pca_ = PCA(max_pca if self.n_pca is None else self.n_pca).fit(X)
        if len(self.pca_.components_) > max_pca:       # Chan ca n_pca dang int lan float ve n - K
            for name in ("components_", "explained_variance_", "explained_variance_ratio_"):
                setattr(self.pca_, name, getattr(self.pca_, name)[:max_pca])
        self.lda_ = LDA(self.n_lda, self.reg).fit(self.pca_.transform(X), y)
        # To hop phep chieu ve khong gian pixel goc: w_pixel = w_lda^T P, shape (k, d)
        self.components_ = self.lda_.components_ @ self.pca_.components_
        return self

    def transform(self, X):
        self._check_fitted()
        return self.lda_.transform(self.pca_.transform(X))

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    def fisherfaces(self, img_shape, k=None):
        """Lay top-k fisherfaces dang anh (k, h, w) da chuan hoa L2 rieng de truc quan hoa."""
        self._check_fitted()
        k = len(self.components_) if k is None else min(k, len(self.components_))
        comps = self.components_[:k].copy()
        norms = np.linalg.norm(comps, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        comps /= norms
        return comps.reshape(k, *img_shape)
