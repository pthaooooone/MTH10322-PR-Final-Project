"""k-NN tự cài (TV2)."""
import numpy as np


class KNN:
    def __init__(self, k=1):
        self.k = k

    def fit(self, X, y):
        """TODO (TV2): lưu tập huấn luyện."""
        raise NotImplementedError

    def predict(self, X):
        """TODO (TV2): khoảng cách Euclid, bỏ phiếu k láng giềng gần nhất."""
        raise NotImplementedError
