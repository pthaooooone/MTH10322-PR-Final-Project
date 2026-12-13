"""K-Means tự cài đặt bằng NumPy (TV3)."""
import numpy as np

def _sq_dist(X, C):
    """
    Bình phương khoảng cách Euclid từ mọi điểm trong X tới mọi tâm trong C.
    
    Dùng khai triển ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2 để tính cả ma trận
    bằng một phép nhân ma trận, thay vì vòng lặp n*m lần.

    Tham số:
        X: (n, d) dữ liệu
        C: (m, d) các tâm (m có thể là k hoặc số ứng viên)
    Trả về:
        D: (n, m), D[i, j] = ||X[i] - C[j]||^2
    """
    # (n,1) - (n,m) + (1,m) -> broadcast thành (n,m)
    d = (X**2).sum(1)[:, None] - 2 * X @ C.T + (C**2).sum(1)[None, :]
    return np.maximum(d, 0.0)

def _kmeans_pp_init(X, n_clusters, rng):
    """
    Khởi tạo tâm cụm bằng k-means++ (Arthur & Vassilvitskii, 2007), greedy.

    Chọn ngẫu nhiên đều trong X, mỗi tâm kế tiếp: rút n_local ứng viên với xác suất ∝ D(x)^2, 
    trong đó D(x) là khoảng cách từ x tới tâm gần nhất đã chọn; 
    rồi giữ ứng viên làm tổng D^2 của toàn bộ dữ liệu nhỏ nhất.

    Tham số:
        X   : (n, d) ma trận dữ liệu
        n_clusters   : số cụm
        rng : numpy.random.Generator
    Trả về:
        C   : (n_clusters, d) các tâm khởi tạo
    """
    n = len(X)
    n_local = 2 + int(np.log(n_clusters))                      # số ứng viên thử ở mỗi bước
    C = np.empty((n_clusters, X.shape[1]))
    C[0] = X[rng.integers(n)]
    closest = _sq_dist(X, C[:1]).ravel()              # D^2 tới tâm gần nhất, shape (n,)
    for j in range(1, n_clusters):
        total = closest.sum()
        p = closest / total if total > 0 else np.full(n, 1.0 / n)
        cand = rng.choice(n, size=n_local, p=p)       # chỉ số n_local ứng viên để chọn 
        d_cand = np.minimum(closest[:, None], _sq_dist(X, X[cand]))   # (n, n_local)
        best = d_cand.sum(0).argmin()                 # ứng viên làm giảm tổng D^2 nhiều nhất
        C[j] = X[cand[best]]
        closest = d_cand[:, best]
    return C


class KMeans:
    """
    n_clusters : số cụm k.
    init       : 'kmeans++' (mặc định) hoặc 'random' (chọn k điểm dữ liệu ngẫu nhiên không lặp).
    n_init     : số lần chạy với khởi tạo khác nhau, giữ lần có inertia nhỏ nhất.
    max_iter   : số vòng lặp tối đa cho mỗi lần chạy.
    tol        : dừng khi tổng bình phương độ dịch tâm <= tol * (phương sai trung bình của dữ liệu).
                 Dùng ngưỡng tương đối nên không phụ thuộc thang đo đặc trưng.
    seed       : hạt giống ngẫu nhiên (mặc định 42, giống config.SEED).

    Cụm rỗng ở bước cập nhật được gán lại cho điểm đang xa tâm của nó nhất (mỗi điểm chỉ dùng một lần).

    Thuộc tính sau fit:
        cluster_centers_ (k, d)  tâm các cụm
        labels_ (n,)             nhãn cụm của từng mẫu huấn luyện
        inertia_                 tổng bình phương khoảng cách từ mỗi mẫu tới tâm của nó (nhỏ hơn = chặt hơn)
        n_iter_                  số vòng lặp của lần chạy tốt nhất
    """

    def __init__(self, n_clusters, init="kmeans++", n_init=10, max_iter=300, tol=1e-6, seed=42):
        if init not in ("kmeans++", "random"):
            raise ValueError(f"init phải là 'kmeans++' hoặc 'random', nhận được {init!r}")
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed

    def _run(self, X, rng, tol_abs):
        """
        Một lần chạy K-Means (Lloyd) từ một điểm khởi tạo.

        Lặp: gán mỗi điểm về tâm gần nhất -> cập nhật tâm = trung bình cụm,
        cho đến khi tâm dịch chuyển <= tol * (phương sai trung bình của dữ liệu) hoặc đạt max_iter.
        Cụm rỗng được đặt lại tại điểm xa tâm của nó nhất.

        Tham số:
            X       : (n, d) dữ liệu
            rng     : numpy.random.Generator
            tol_abs : ngưỡng tuyệt đối để dừng
            
        Trả về: (centers, labels, inertia, n_iter)
            inertia = tổng bình phương khoảng cách từ mỗi điểm tới tâm của nó.
        """
        n, k = len(X), self.n_clusters
        if self.init == "kmeans++":
            C = _kmeans_pp_init(X, k, rng)
        else:
            C = X[rng.choice(n, k, replace=False)].copy()

        for it in range(self.max_iter):
            D = _sq_dist(X, C)
            lab = D.argmin(1)                                   # bước gán
            new_C = C.copy()
            counts = np.bincount(lab, minlength=k)
            for j in np.flatnonzero(counts):                    # bước cập nhật tâm
                new_C[j] = X[lab == j].mean(0)
            empty = np.flatnonzero(counts == 0)
            if len(empty):                                      # cụm rỗng -> điểm xa tâm hiện tại nhất
                far = np.argsort(D[np.arange(n), lab])[::-1][:len(empty)]
                new_C[empty] = X[far]
            shift = ((new_C - C) ** 2).sum()
            C = new_C
            if shift <= tol_abs:
                break
        D = _sq_dist(X, C)
        lab = D.argmin(1)
        return C, lab, float(D[np.arange(n), lab].sum()), it + 1

    def fit(self, X, y=None):
        """Chạy K-Means n_init lần, giữ lần có inertia nhỏ nhất. y bị bỏ qua (học không giám sát). Trả về self."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X phải là mảng 2 chiều (n_samples, n_features).")
        if not (1 <= self.n_clusters <= len(X)):
            raise ValueError(f"n_clusters={self.n_clusters} không hợp lệ cho {len(X)} mẫu.")
        
        rng = np.random.default_rng(self.seed)
        tol_abs = self.tol * float(np.mean(X.var(axis=0)))
        best = None
        
        for _ in range(self.n_init):
            r = self._run(X, rng, tol_abs)
            if best is None or r[2] < best[2]:
                best = r
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, X):
        """Gán mỗi mẫu của X về tâm gần nhất."""
        return _sq_dist(np.asarray(X, dtype=np.float64), self.cluster_centers_).argmin(1)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_

    def transform(self, X):
        """Khoảng cách Euclid tới từng tâm cụm, (n, k)."""
        return np.sqrt(_sq_dist(np.asarray(X, dtype=np.float64), self.cluster_centers_))