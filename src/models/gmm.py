"""GMM tự cài bằng thuật toán EM (TV3)."""

import numpy as np
from .kmeans import KMeans

_COV_TYPES = ("spherical", "diag", "full")

def _log_sum_exp(a, axis=1):
    """
    log(sum(exp(a))) tính ổn định số, theo trục `axis`.

    Trừ max trước khi lấy exp để tránh underflow: với 100 chiều, log-likelihood có thể
    cỡ -1000, mà exp(-1000) = 0 trong float64 -> log(0) = -inf.
    
    Tham số:
        a: mảng đầu vào
        axis: trục để tính logsumexp
    Trả về:
        log(sum(exp(a), axis=axis)), shape = a.shape[:axis] + a.shape[axis+1:]
    """
    m = a.max(axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis, keepdims=True))).squeeze(axis)

def _chol(S):
    """
    Cholesky có 'jitter' tự tăng nếu ma trận gần suy biến.
    
    Tham số:
        S: ma trận hiệp phương sai (d, d)
    Trả về:
        L: ma trận tam giác dưới (d, d) sao cho S = L L^T
    """
    jitter = 0.0
    scale = max(float(np.trace(S)) / len(S), 1e-12)
    for _ in range(8):
        try:
            return np.linalg.cholesky(S + jitter * np.eye(len(S)))
        except np.linalg.LinAlgError:
            jitter = scale * 1e-10 if jitter == 0 else jitter * 10
    raise np.linalg.LinAlgError("Ma trận hiệp phương sai không xác định dương, hãy tăng reg.")


class GMM:
    """
    Gaussian Mixture Model, huấn luyện bằng EM, khởi tạo từ K-Means.

    n_components : số thành phần K.
    cov_type     : 'spherical' (một phương sai/thành phần) | 'diag' (đường chéo) | 'full'.
    n_init       : số lần chạy EM (mỗi lần khởi tạo từ một lần K-Means khác seed), giữ lần có likelihood cao nhất.
    max_iter     : số vòng EM tối đa.
    tol          : dừng khi log-likelihood trung bình mỗi mẫu tăng ít hơn tol.
    reg          : cộng vào đường chéo hiệp phương sai để tránh suy biến (số mẫu ít, chiều lớn).
    relative_reg : True -> reg được nhân với phương sai trung bình của dữ liệu (không phụ thuộc thang đo
                   đặc trưng); False -> reg dùng như giá trị tuyệt đối (giống reg_covar của scikit-learn).
    seed         : hạt giống ngẫu nhiên (mặc định 42, giống config.SEED).

    Thuộc tính sau fit:
        weights_ (K,)            trọng số trộn pi_k
        means_ (K, d)            tâm mu_k
        covariances_             spherical: (K,) | diag: (K, d) | full: (K, d, d)
        labels_ (n,)             thành phần có xác suất cao nhất của từng mẫu huấn luyện
        loglik_                  tổng log-likelihood của lần chạy tốt nhất
        bic_, n_params_          BIC và số tham số tự do
        n_iter_, converged_      số vòng EM và cờ hội tụ của lần chạy tốt nhất
        loglik_history_          log-likelihood sau mỗi vòng EM (để vẽ đường hội tụ)
        reg_abs_                 giá trị reg tuyệt đối thực sự đã dùng
    """

    def __init__(self, n_components, cov_type="diag", n_init=3, max_iter=200, tol=1e-4,
                 reg=1e-3, relative_reg=True, seed=42):
        if cov_type not in _COV_TYPES:
            raise ValueError(f"cov_type phải thuộc {_COV_TYPES}, nhận được {cov_type!r}")
        self.n_components = n_components
        self.cov_type = cov_type
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.reg = reg
        self.relative_reg = relative_reg
        self.seed = seed

    # ------------------------------------------------------------------ các bước EM
    def _log_gauss(self, X, means, covs):
        """
        log N(x | mu_k, Sigma_k) cho mọi điểm và mọi thành phần.

        log N = -0.5 * (d*log(2*pi) + log|Sigma| + (x-mu)^T Sigma^-1 (x-mu)).
        Số hạng cuối là bình phương khoảng cách Mahalanobis. Với 'full', dùng Cholesky
        Sigma = L L^T: giải L z = (x-mu) rồi maha = ||z||^2, log|Sigma| = 2*sum(log diag L),
        tránh tính nghịch đảo ma trận.

        Tham số:
            X: (n, d) dữ liệu
            means: (K, d) tâm các thành phần
            covs: hiệp phương sai theo cov_type:
                spherical: (K,)  -> Sigma_k = covs[k] * I_d
                diag: (K, d)     -> Sigma_k = diag(covs[k])
                full: (K, d, d)  -> Sigma_k = covs[k]
        Trả về: 
            out: (n, K) log N(x_i | mu_k, Sigma_k)
        """
        n, d = X.shape
        out = np.empty((n, self.n_components))
        for k in range(self.n_components):
            diff = X - means[k]
            if self.cov_type == "full":
                L = _chol(covs[k])
                z = np.linalg.solve(L, diff.T)                  # L z = diff^T
                maha = (z ** 2).sum(0)
                logdet = 2.0 * np.log(np.diag(L)).sum()
            elif self.cov_type == "diag":
                maha = (diff ** 2 / covs[k]).sum(1)
                logdet = np.log(covs[k]).sum()
            else:
                maha = (diff ** 2).sum(1) / covs[k]
                logdet = d * np.log(covs[k])
            out[:, k] = -0.5 * (d * np.log(2.0 * np.pi) + logdet + maha)
        return out

    def _mstep(self, X, R, reg):
        """
        Bước M: cập nhật tham số từ trách nhiệm R (n, K).

        N_k = sum_i R[i,k];  pi_k = N_k / n;  mu_k = sum_i R[i,k] x_i / N_k;
        Sigma_k = sum_i R[i,k] (x_i - mu_k)(x_i - mu_k)^T / N_k  (+ reg ở đường chéo).
        Với K-Means cứng (R là one-hot) đây chính là trung bình và hiệp phương sai của từng cụm.

        Tham số:
            X: (n, d) dữ liệu
            R: (n, K) trách nhiệm p(k | x_i)
            reg: cộng vào đường chéo hiệp phương sai để tránh suy biến
        Trả về: 
            (weights, means, covs). Cộng 1e-10 vào N_k để không chia cho 0 khi thành phần rỗng.
        """
        n, d = X.shape
        Nk = R.sum(0) + 1e-10
        weights = Nk / n
        means = (R.T @ X) / Nk[:, None]
        covs = []
        for k in range(self.n_components):
            diff = X - means[k]
            if self.cov_type == "full":
                S = (R[:, k, None] * diff).T @ diff / Nk[k] + reg * np.eye(d)
            elif self.cov_type == "diag":
                S = (R[:, k, None] * diff ** 2).sum(0) / Nk[k] + reg
            else:
                S = (R[:, k] * (diff ** 2).sum(1)).sum() / (Nk[k] * d) + reg
            covs.append(S)
        return weights, means, np.array(covs)

    def _estep(self, X, params):
        """
        Bước E: trách nhiệm R[i,k] = p(k | x_i) = pi_k N(x_i|k) / sum_j pi_j N(x_i|j) (quy tắc Bayes).

        Tính trong không gian log rồi trừ log-evidence để R mỗi hàng có tổng bằng 1.
        
        Tham số:
            X: (n, d) dữ liệu
            params: (weights, means, covs)
        Trả về: 
            (R (n, K), tổng log-likelihood).
        """
        weights, means, covs = params
        lp = self._log_gauss(X, means, covs) + np.log(weights)
        ll = _log_sum_exp(lp)
        return np.exp(lp - ll[:, None]), float(ll.sum())

    def _run(self, X, seed, reg):
        """
        Một lần chạy EM, khởi tạo từ một lần K-Means (nhãn cứng -> R one-hot -> M-step).

        Dừng khi log-likelihood trung bình mỗi mẫu đổi ít hơn tol hoặc đạt max_iter.
        Trả về: (loglik, n_iter, params, history, converged).
        """
        n = len(X)
        km = KMeans(self.n_components, n_init=1, seed=seed).fit(X)
        R = np.eye(self.n_components)[km.labels_]               # trách nhiệm "cứng" từ K-Means
        params = self._mstep(X, R, reg)
        history, prev, converged = [], -np.inf, False
        for it in range(self.max_iter):
            R, ll = self._estep(X, params)
            history.append(ll)
            params = self._mstep(X, R, reg)
            if abs(ll - prev) / n < self.tol:
                converged = True
                break
            prev = ll
        _, ll = self._estep(X, params)
        return ll, it + 1, params, history, converged

    def fit(self, X, y=None):
        """Huấn luyện GMM trên X (n, d); y bị bỏ qua (học không giám sát). Trả về self."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X phải là mảng 2 chiều (n_samples, n_features).")
        n, d = X.shape
        if not (1 <= self.n_components <= n):
            raise ValueError(f"n_components={self.n_components} không hợp lệ cho {n} mẫu.")
        self.reg_abs_ = self.reg * float(X.var(axis=0).mean()) if self.relative_reg else float(self.reg)

        best = None
        for i in range(self.n_init):
            r = self._run(X, self.seed + i, self.reg_abs_)
            if best is None or r[0] > best[0]:
                best = r
        self.loglik_, self.n_iter_, params, self.loglik_history_, self.converged_ = best
        self.weights_, self.means_, self.covariances_ = params
        self.n_params_ = self._count_params(d)
        self.bic_ = -2.0 * self.loglik_ + self.n_params_ * np.log(n)
        self.labels_ = self.predict(X)
        return self

    def _count_params(self, d):
        """Số tham số tự do: (K-1) trọng số + K*d tâm + tham số hiệp phương sai theo cov_type."""
        K = self.n_components
        cov = {"full": K * d * (d + 1) / 2, "diag": K * d, "spherical": K}[self.cov_type]
        return K - 1 + K * d + cov

    def _params(self):
        return self.weights_, self.means_, self.covariances_

    def predict_proba(self, X):
        """Trách nhiệm p(thành phần k | x), shape (n, K), mỗi hàng có tổng bằng 1."""
        return self._estep(np.asarray(X, dtype=np.float64), self._params())[0]

    def predict(self, X):
        """Nhãn cụm = thành phần có xác suất lớn nhất (gán cứng từ gán mềm)."""
        return self.predict_proba(X).argmax(1)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_

    def score_samples(self, X):
        """log p(x) cho từng mẫu."""
        X = np.asarray(X, dtype=np.float64)
        return _log_sum_exp(self._log_gauss(X, self.means_, self.covariances_) + np.log(self.weights_))

    def score(self, X):
        """Log-likelihood trung bình mỗi mẫu."""
        return float(self.score_samples(X).mean())

    def bic(self, X):
        """BIC = -2 log L(X) + p ln n; càng nhỏ càng tốt. Dùng để chọn số thành phần K."""
        X = np.asarray(X, dtype=np.float64)
        return float(-2.0 * self.score_samples(X).sum() + self.n_params_ * np.log(len(X)))

    def aic(self, X):
        """AIC = -2 log L(X) + 2p; phạt tham số nhẹ hơn BIC."""
        X = np.asarray(X, dtype=np.float64)
        return float(-2.0 * self.score_samples(X).sum() + 2.0 * self.n_params_)