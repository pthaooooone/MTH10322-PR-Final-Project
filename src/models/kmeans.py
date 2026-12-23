"""K-Means tự cài (TV3)."""
import numpy as np


class KMeans:
    def __init__(self, n_clusters, max_iter=100, seed=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.seed = seed

    def fit(self, X):
        """TODO (TV3): khởi tạo tâm cụm, lặp gán cụm và cập nhật tâm. Lưu cluster_centers_, labels_."""
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
