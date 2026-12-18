"""Giam chieu PCA (Eigenfaces) tu cai dat bang NumPy (TV2)."""
import numpy as np


class PCA:
    """PCA (Eigenfaces) qua SVD cua du lieu da tru trung binh.

    Tu dong dung dual trick (Turk & Pentland) qua Gram matrix Xc Xc^T khi d > n.
    n_components: int >= 1 (so chieu giu lai), float trong (0, 1] (ti le phuong sai tich luy),
    hoac None (giu tat ca). Hang toi da sau khi tru trung binh la min(n - 1, d).
    """

    def __init__(self, n_components=None):
        self.n_components = n_components

    def _check_fitted(self):
        if not hasattr(self, "components_"):
            raise RuntimeError("Cần gọi fit() trước khi sử dụng PCA.")

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X phải là mảng 2D không rỗng (n_samples, n_features).")
        n, d = X.shape
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_

        if np.allclose(Xc, 0.0):
            # Edge case du lieu hang so (hoac n == 1): thong nhat tra ve 1 truc don vi cho ca dual/primal
            S = np.zeros(1, dtype=np.float64)
            Vt = np.zeros((1, d), dtype=np.float64)
            Vt[0, 0] = 1.0
        elif d > n:
            # Dual trick (Turk & Pentland): phan ra Gram matrix (n x n) thay vi SVD (n x d)
            gram = Xc @ Xc.T
            gram = 0.5 * (gram + gram.T)
            w, U = np.linalg.eigh(gram)
            order = np.argsort(w)[::-1]
            w, U = w[order], U[:, order]
            keep = w > max(w[0], 0.0) * 1e-12
            S = np.sqrt(w[keep])
            Vt = (Xc.T @ U[:, keep] / S).T
        else:
            _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            r = max(min(n - 1, d), 1)
            S, Vt = S[:r], Vt[:r]

        # Co dinh dau: phan tu co tri tuyet doi lon nhat cua moi vector luon duong de tai lap
        pivot = np.argmax(np.abs(Vt), axis=1)
        signs = np.sign(Vt[np.arange(len(S)), pivot])
        signs[signs == 0] = 1.0
        Vt = Vt * signs[:, None]

        var = S ** 2 / max(n - 1, 1)
        ratio = var / var.sum() if var.sum() > 0 else var
        k = self._resolve_k(ratio)

        self.components_ = Vt[:k]                      # (k, d), moi hang la mot eigenface
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        self.all_variance_ratio_ = ratio               # Toan bo pho phuong sai dung ve scree plot
        return self

    def _resolve_k(self, ratio):
        nc = self.n_components
        if nc is None:
            return len(ratio)
        if isinstance(nc, (int, np.integer)) and not isinstance(nc, bool):
            if nc < 1:
                raise ValueError(f"n_components phải >= 1 (nhận {nc})")
            return int(min(nc, len(ratio)))
        if isinstance(nc, (float, np.floating)) and 0 < nc <= 1:
            return int(min(np.searchsorted(np.cumsum(ratio), nc) + 1, len(ratio)))
        raise ValueError(f"n_components phải là số nguyên >= 1 hoặc số thực trong (0, 1], nhận {nc!r}")

    def transform(self, X):
        self._check_fitted()
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.mean_.shape[0]:
            raise ValueError(f"X phải có shape (n, {self.mean_.shape[0]}), nhận {X_arr.shape}")
        return (X_arr - self.mean_) @ self.components_.T

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def inverse_transform(self, Z):
        self._check_fitted()
        Z_arr = np.asarray(Z, dtype=np.float64)
        return Z_arr @ self.components_ + self.mean_

    def eigenfaces(self, img_shape, k=None):
        """Lay top-k eigenfaces dang anh (k, h, w) de truc quan hoa."""
        self._check_fitted()
        k = len(self.components_) if k is None else min(k, len(self.components_))
        return self.components_[:k].reshape(k, *img_shape)
