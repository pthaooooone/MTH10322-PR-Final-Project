import numpy as np


class PCA:
    """
    PCA (Eigenfaces) qua SVD của dữ liệu đã trừ trung bình (dùng dual trick khi số chiều d > số mẫu n).
    X_c = X - mean = U S V^T  =>  các cột của V là eigenvector của ma trận hiệp phương sai,
    phương sai thành phần k là S_k^2 / (n - 1).

    n_components: số nguyên >= 1 (số chiều giữ lại), số thực trong (0, 1] (giữ đủ tỉ lệ phương sai đó;
    1.0 = giữ 100%), hoặc None (giữ tất cả). Số thành phần tối đa là min(n - 1, d): sau khi trừ trung bình,
    hạng của dữ liệu không vượt quá n - 1.
    """

    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        if Xc.shape[1] > n:
            # Dual trick (Turk & Pentland): phân rã ma trận Gram Xc Xc^T (n x n) thay vì SVD (n x d).
            # Xc Xc^T = U S^2 U^T  =>  V = Xc^T U / S. Bỏ các thành phần có S ~ 0 (hạng <= n - 1).
            w, U = np.linalg.eigh(Xc @ Xc.T)
            order = np.argsort(w)[::-1]
            w, U = w[order], U[:, order]
            keep = w > max(w[0], 0.0) * 1e-12
            if not np.any(keep):
                # Ma tr?n h?ng s? (Xc = 0): gi? t?i thi?u 1 th?nh ph?n nh? nh?nh primal
                _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
                S, Vt = S[:1], Vt[:1]
            else:
                S = np.sqrt(w[keep])
                Vt = (Xc.T @ U[:, keep] / S).T
        else:
            _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            r = max(min(n - 1, Xc.shape[1]), 1)          # cùng quy ước với nhánh dual
            S, Vt = S[:r], Vt[:r]

        # Cố định dấu: thành phần có |giá trị| lớn nhất của mỗi vector luôn dương (kết quả lặp lại được)
        pivot = np.argmax(np.abs(Vt), axis=1)
        signs = np.sign(Vt[np.arange(len(S)), pivot])
        signs[signs == 0] = 1.0
        Vt = Vt * signs[:, None]

        var = S ** 2 / max(n - 1, 1)
        ratio = var / var.sum() if var.sum() > 0 else var
        k = self._resolve_k(ratio)

        self.components_ = Vt[:k]                      # (k, d), mỗi hàng là một eigenface
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        self.all_variance_ratio_ = ratio               # toàn bộ phổ, dùng vẽ đường cong khảo sát số chiều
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
        return (np.asarray(X, dtype=np.float64) - self.mean_) @ self.components_.T

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_

    def eigenfaces(self, img_shape, k=None):
        """Top-k eigenface dạng ảnh (k, h, w) để trực quan hoá."""
        k = len(self.components_) if k is None else min(k, len(self.components_))
        return self.components_[:k].reshape(k, *img_shape)
