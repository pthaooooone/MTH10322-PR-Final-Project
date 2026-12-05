"""Unit tests cho các model (TV2, TV3).

Chạy từ thư mục gốc repository:
    python -m pytest tests/ -v
"""
import numpy as np
import pytest

from src.models.softmax_regression import SoftmaxRegression


def test_softmax_gradient():
    """So sánh gradient thật trong model với sai phân hữu hạn, gồm L2."""
    X = np.array([[0.2, -0.4], [1.1, 0.3], [-0.6, 0.8]])
    y = np.array([0, 2, 1])
    model = SoftmaxRegression(lam=0.2)
    model.W = np.array([[0.3, -0.2, 0.1], [0.1, 0.4, -0.3]])
    model.b = np.array([0.1, -0.2, 0.2])
    _, dW, db = model._loss_and_grad(X, y)
    eps = 1e-5
    for param, grad in [(model.W, dW), (model.b, db)]:
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + eps
            plus = model._loss_and_grad(X, y)[0]
            param[idx] = old - eps
            minus = model._loss_and_grad(X, y)[0]
            param[idx] = old
            np.testing.assert_allclose(grad[idx], (plus - minus) / (2 * eps), rtol=1e-5, atol=1e-7)


# TODO (TV2): test k-NN trên tập nhỏ biết trước nhãn.
# TODO (TV3): test K-Means, GMM trên dữ liệu hai cụm tách rời; đối chiếu scikit-learn.
