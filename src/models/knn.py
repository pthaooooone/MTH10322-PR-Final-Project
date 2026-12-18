"""Bo phan lop k-Nearest Neighbors (k-NN) tu cai dat bang NumPy (TV2)."""
import numpy as np


def _pairwise(A, B, metric):
    """Tinh ma tran khoang cach kich thuoc (len(A), len(B))."""
    if metric == "euclidean":
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.sqrt(np.maximum(d2, 0.0))
    if metric == "cosine":
        An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
        Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
        return np.maximum(1.0 - An @ Bn.T, 0.0)

    # Cac metric theo tung toa do: chia theo block de tranh tran RAM voi chieu lon
    D = np.empty((len(A), len(B)), dtype=np.float64)
    step = max(1, int(2e7 // max(B.size, 1)))
    for s in range(0, len(A), step):
        diff_in = A[s:s + step, None, :]
        if metric == "manhattan":
            D[s:s + step] = np.abs(diff_in - B[None]).sum(-1)
        elif metric == "chi2":  # Khoang cach chi-binh phuong, phu hop cho histogram LBP
            D[s:s + step] = 0.5 * ((diff_in - B[None]) ** 2 / (diff_in + B[None] + 1e-10)).sum(-1)
        else:
            raise ValueError(f"metric không hợp lệ: {metric!r}")
    return D


class KNN:
    """Bo phan lop k-NN tu cai dat bang NumPy.

    metric: 'euclidean' | 'manhattan' | 'cosine' | 'chi2' (chi2 chi nhan dac trung khong am).
    weights: 'uniform' (moi lang gieng 1 phieu) | 'distance' (trong so = 1 / khoang cach).
    Tie-break khi hoa phieu: chon lop cua lang gieng gan nhat trong nhom hoa.
    """

    def __init__(self, k=1, metric="euclidean", weights="uniform"):
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(f"k phải là số nguyên >= 1, nhận {k!r}")
        if metric not in ("euclidean", "manhattan", "cosine", "chi2"):
            raise ValueError(f"metric không hợp lệ: {metric!r}")
        if weights not in ("uniform", "distance"):
            raise ValueError(f"weights không hợp lệ: {weights!r}")
        self.k = int(k)
        self.metric = metric
        self.weights = weights

    def _check_fitted(self):
        if not hasattr(self, "X_"):
            raise RuntimeError("Cần gọi fit() trước khi dự đoán.")

    def _check_nonneg(self, X):
        if self.metric == "chi2" and (X < 0).any():
            raise ValueError("metric 'chi2' chỉ dùng cho đặc trưng không âm (ví dụ histogram LBP), "
                             "không dùng cho đặc trưng PCA/LDA")

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] == 0:
            raise ValueError("X phải là mảng 2D, y là mảng 1D cùng số mẫu > 0.")
        self._check_nonneg(X_arr)
        self.X_ = X_arr
        self.classes_, self.y_ = np.unique(y_arr, return_inverse=True)
        return self

    def kneighbors(self, X):
        """Tra ve (khoang cach, chi so) cua k lang gieng gan nhat, sap theo khoang cach tang dan."""
        self._check_fitted()
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.X_.shape[1]:
            raise ValueError(f"X phải có shape (n, {self.X_.shape[1]}), nhận {X_arr.shape}")
        self._check_nonneg(X_arr)
        D = _pairwise(X_arr, self.X_, self.metric)
        k = min(self.k, len(self.X_))
        idx = np.argsort(D, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(D, idx, axis=1), idx

    def predict(self, X):
        dist, idx = self.kneighbors(X)
        labels = self.y_[idx]
        K = len(self.classes_)
        pred = np.empty(len(labels), dtype=int)
        for i in range(len(labels)):
            w = 1.0 / (dist[i] + 1e-12) if self.weights == "distance" else None
            votes = np.bincount(labels[i], weights=w, minlength=K)
            # Dung atol=0.0 de tranh xem nham cac phieu nho (< 1e-8 khi khoang cach lon) la hoa
            tied = np.isclose(votes, votes.max(), rtol=1e-9, atol=0.0)
            # labels[i] da sap theo khoang cach tang dan -> phan tu dau tien trong nhom hoa la gan nhat
            pred[i] = next(c for c in labels[i] if tied[c])
        return self.classes_[pred]
