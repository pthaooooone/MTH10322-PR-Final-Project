"""LDA / Fisherfaces tự cài (TV2).

Lưu ý: chạy trên đầu ra của PCA (Fisherfaces), vì ma trận tán xạ trong lớp
suy biến khi số chiều lớn hơn số mẫu.
"""
import numpy as np


class LDA:
    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X, y):
        """TODO (TV2): ma trận tán xạ trong lớp, giữa các lớp, giải bài toán riêng suy rộng."""
        raise NotImplementedError

    def transform(self, X):
        raise NotImplementedError

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)
