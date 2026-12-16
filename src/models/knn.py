import numpy as np


def _pairwise(A, B, metric):
    """Ma trận khoảng cách (len(A), len(B))."""
    if metric == "euclidean":
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.sqrt(np.maximum(d2, 0.0))
    if metric == "cosine":
        An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
        Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
        return np.maximum(1.0 - An @ Bn.T, 0.0)

    # Các khoảng cách theo từng toạ độ: tính theo khối để không tốn bộ nhớ
    D = np.empty((len(A), len(B)))
    step = max(1, int(2e7 // max(B.size, 1)))
    for s in range(0, len(A), step):
        diff_in = A[s:s + step, None, :]
        if metric == "manhattan":
            D[s:s + step] = np.abs(diff_in - B[None]).sum(-1)
        elif metric == "chi2":  # chi-bình phương, phù hợp so sánh histogram LBP
            D[s:s + step] = 0.5 * ((diff_in - B[None]) ** 2 / (diff_in + B[None] + 1e-10)).sum(-1)
        else:
            raise ValueError(f"metric không hợp lệ: {metric!r}")
    return D


class KNN:
    """
    k-NN from scratch.
    metric: 'euclidean' | 'manhattan' | 'cosine' | 'chi2'.
    weights: 'uniform' (mỗi láng giềng 1 phiếu) | 'distance' (phiếu = 1 / khoảng cách).
    Khi hoà phiếu, chọn lớp có láng giềng gần nhất trong số các lớp hoà.
    """

    def __init__(self, k=1, metric="euclidean", weights="uniform"):
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(f"k phải là số nguyên >= 1, nhận {k!r}")
        if metric not in ("euclidean", "manhattan", "cosine", "chi2"):
            raise ValueError(f"metric không hợp lệ: {metric!r}")
        if weights not in ("uniform", "distance"):
            raise ValueError(f"weights không hợp lệ: {weights!r}")
        self.k = k
        self.metric = metric
        self.weights = weights

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=np.float64)
        self._check_nonneg(self.X_)
        self.classes_, self.y_ = np.unique(y, return_inverse=True)
        return self

    def _check_nonneg(self, X):
        if self.metric == "chi2" and (X < 0).any():
            raise ValueError("metric 'chi2' chỉ dùng cho đặc trưng không âm (ví dụ histogram LBP), "
                             "không dùng cho đặc trưng PCA/LDA")

    def kneighbors(self, X):
        """Trả về (khoảng cách, chỉ số) của k láng giềng gần nhất, sắp theo khoảng cách tăng dần."""
        X = np.asarray(X, dtype=np.float64)
        self._check_nonneg(X)
        D = _pairwise(X, self.X_, self.metric)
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
            tied = np.isclose(votes, votes.max(), rtol=1e-9, atol=0.0)
            # labels[i] đã sắp theo khoảng cách: láng giềng đầu tiên thuộc nhóm hoà là láng giềng gần nhất
            pred[i] = next(c for c in labels[i] if tied[c])
        return self.classes_[pred]
