"""GMM tự cài (TV3)."""
import numpy as np


class GMM:
    def __init__(self, n_components, max_iter=100, seed=42):
        self.n_components = n_components
        self.max_iter = max_iter
        self.seed = seed

    def fit(self, X):
        """TODO (TV3): thuật toán EM. Lưu weights_, means_, covariances_."""
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def bic(self, X):
        """TODO (TV3): tiêu chí BIC để chọn số thành phần."""
        raise NotImplementedError
