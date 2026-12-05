"""PCA / Eigenfaces tự cài (TV2)."""
import numpy as np


class PCA:
    """PCA qua SVD hoặc eigen-decomposition."""

    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        """TODO (TV2): tính mean_, components_, explained_variance_ratio_."""
        raise NotImplementedError

    def transform(self, X):
        raise NotImplementedError

    def fit_transform(self, X):
        return self.fit(X).transform(X)
