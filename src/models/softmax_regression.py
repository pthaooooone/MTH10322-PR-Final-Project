"""Softmax Regression voi mini-batch SGD va L2 regularization (TV2).

Tai su dung va mo rong tu do an giua ky (MNIST) cua nhom: bo sung anh xa nhan bat ky,
va tuy chon standardize=True (chuan hoa z-score tinh rieng tren tap train).
"""
import numpy as np


def _is_int(val):
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


class SoftmaxRegression:
    """Softmax Regression huan luyen bang mini-batch SGD voi L2 regularization.

    standardize=True: chuan hoa z-score tung dac trung bang mean/std tinh CHI tren tap train;
    dac trung hang so tren train giu sd=1 de tranh chia cho 0 hoac no so khi suy luan.
    Mac dinh False de giu tuong thich voi cau hinh cua do an giua ky.
    """

    def __init__(self, lr=0.1, max_epochs=20, batch_size=128, lam=1e-3, seed=42, standardize=False):
        if lr <= 0:
            raise ValueError(f"lr phải > 0, nhận {lr!r}")
        if not _is_int(max_epochs) or max_epochs < 1:
            raise ValueError(f"max_epochs phải là số nguyên >= 1, nhận {max_epochs!r}")
        if not _is_int(batch_size) or batch_size < 1:
            raise ValueError(f"batch_size phải là số nguyên >= 1, nhận {batch_size!r}")
        if lam < 0:
            raise ValueError(f"lam phải >= 0, nhận {lam!r}")
        self.lr = float(lr)
        self.max_epochs = int(max_epochs)
        self.batch_size = int(batch_size)
        self.lam = float(lam)
        self.seed = seed
        self.standardize = bool(standardize)

    def _softmax(self, z):
        z = z - z.max(axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / exp_z.sum(axis=1, keepdims=True)

    def _cross_entropy(self, logits, y):
        """Cross-Entropy tu logits, dung log-sum-exp de tranh tran so va log(0)."""
        z = logits - logits.max(axis=1, keepdims=True)
        return np.mean(np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(y)), y])

    def _loss_and_grad(self, X, y):
        """Tinh Cross-Entropy + L2 loss va gradient; L2 chi phat tren W."""
        N = len(X)
        logits = X @ self.W + self.b
        probs = self._softmax(logits)
        diff = probs
        diff[np.arange(N), y] -= 1.0
        diff /= N
        grad_W = X.T @ diff + self.lam * self.W
        grad_b = diff.sum(axis=0)
        loss = self._cross_entropy(logits, y) + 0.5 * self.lam * np.sum(self.W ** 2)
        return loss, grad_W, grad_b

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0] or X.shape[0] == 0:
            raise ValueError("X phải là mảng 2D, y là mảng 1D cùng số mẫu > 0.")
        if self.standardize:
            self.mu_ = X.mean(axis=0)
            self.sd_ = X.std(axis=0)
            self.sd_[self.sd_ < 1e-8] = 1.0
            X = (X - self.mu_) / self.sd_

        rng = np.random.default_rng(self.seed)
        N, d = X.shape
        # Anh xa nhan bat ky (khong lien tuc) ve 0..K-1
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        self.W = np.zeros((d, K), dtype=np.float64)
        self.b = np.zeros(K, dtype=np.float64)

        self.loss_history = []
        for _ in range(self.max_epochs):
            indices = rng.permutation(N)
            for start in range(0, N, self.batch_size):
                idx = indices[start:start + self.batch_size]
                _, grad_W, grad_b = self._loss_and_grad(X[idx], y_idx[idx])
                self.W -= self.lr * grad_W
                self.b -= self.lr * grad_b

            loss, _, _ = self._loss_and_grad(X, y_idx)
            self.loss_history.append(float(loss))
        return self

    def predict(self, X):
        if not hasattr(self, "W"):
            raise RuntimeError("Cần gọi fit() trước khi dự đoán.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.W.shape[0]:
            raise ValueError(f"X phải có shape (n, {self.W.shape[0]}), nhận {X.shape}")
        if self.standardize:
            X = (X - self.mu_) / self.sd_
        logits = X @ self.W + self.b
        return self.classes_[np.argmax(logits, axis=1)]
