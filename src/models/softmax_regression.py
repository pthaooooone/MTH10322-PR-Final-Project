import numpy as np

class SoftmaxRegression:
    """
    Phân lớp tuyến tính Softmax Regression (Multinomial Logistic Regression).
    Huấn luyện bằng Mini-batch Gradient Descent theo lý thuyết comp3242 (Ch.2).

    Early stopping (tùy chọn): truyền X_val, y_val và patience vào fit(). Sau mỗi epoch
    mô hình được đánh giá trên validation; nếu chỉ số theo dõi không cải thiện quá
    `min_delta` trong `patience` epoch liên tiếp thì dừng và khôi phục trọng số tốt nhất.
    """
    def __init__(self, lr=0.1, max_epochs=20, batch_size=128, lam=1e-3, seed=42):
        self.lr = lr
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.lam = lam  # Điều chuẩn L2 (weight decay)
        self.seed = seed

    def _softmax(self, z):
        """Softmax trừ z_max để ổn định số học chống tràn số (comp3242 mục 7.1)"""
        z_shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _evaluate(self, X, y):
        """Cross-entropy trung bình (không gồm L2) và accuracy trên (X, y)."""
        probs = self._softmax(X @ self.W + self.b)
        loss = -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12))
        acc = float(np.mean(self.classes_[np.argmax(probs, axis=1)] == y))
        return float(loss), acc

    def fit(self, X, y, X_val=None, y_val=None, patience=None, min_delta=0.0,
            monitor="val_loss"):
        """
        Nếu cung cấp X_val, y_val: ghi val_loss_history và val_acc_history sau mỗi epoch.
        Nếu thêm patience: bật early stopping theo `monitor` ("val_loss" hoặc "val_acc"),
        khôi phục trọng số của epoch tốt nhất khi dừng.
        Sau fit: best_epoch_ và stopped_epoch_ (đếm từ 1) cho biết epoch tốt nhất và epoch dừng.
        """
        if monitor not in ("val_loss", "val_acc"):
            raise ValueError("monitor phải là 'val_loss' hoặc 'val_acc'.")
        if patience is not None and (X_val is None or y_val is None):
            raise ValueError("Early stopping cần X_val và y_val.")

        rng = np.random.default_rng(self.seed)
        N, d = X.shape
        self.classes_, y_encoded = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        # Validation có thể chứa nhãn khác tập train: báo lỗi rõ ràng.
        if y_val is not None and not np.isin(y_val, self.classes_).all():
            raise ValueError("Validation chứa nhãn chưa xuất hiện trong train")

        # Khởi tạo trọng số W (d, K) và bias b (K,)
        self.W = np.zeros((d, K), dtype=np.float32)
        self.b = np.zeros(K, dtype=np.float32)

        # Mã hóa nhãn One-hot
        Y_onehot = np.zeros((N, K), dtype=np.float32)
        Y_onehot[np.arange(N), y_encoded] = 1.0

        self.loss_history = []
        self.val_loss_history = []
        self.val_acc_history = []
        best_score, best_params, bad_epochs = None, None, 0
        self.best_epoch_ = None
        self.stopped_epoch_ = None

        for epoch in range(self.max_epochs):
            indices = rng.permutation(N)
            for start_idx in range(0, N, self.batch_size):
                batch_idx = indices[start_idx:start_idx + self.batch_size]
                X_batch = X[batch_idx]
                Y_batch = Y_onehot[batch_idx]
                B = len(X_batch)

                # 1. Forward pass
                logits = X_batch @ self.W + self.b
                probs = self._softmax(logits)

                # 2. Gradient (grad = (P - Y) / B)
                diff = (probs - Y_batch) / B
                grad_W = X_batch.T @ diff + self.lam * self.W
                grad_b = np.sum(diff, axis=0)

                # 3. Cập nhật tham số
                self.W -= self.lr * grad_W
                self.b -= self.lr * grad_b

            # Đánh giá loss ở cuối mỗi epoch
            total_logits = X @ self.W + self.b
            total_probs = self._softmax(total_logits)
            loss = -np.mean(np.log(total_probs[np.arange(N), y_encoded] + 1e-12))
            self.loss_history.append(loss)

            if X_val is not None:
                val_loss, val_acc = self._evaluate(X_val, y_val)
                self.val_loss_history.append(val_loss)
                self.val_acc_history.append(val_acc)
                if patience is not None:
                    # Điểm càng lớn càng tốt.
                    score = -val_loss if monitor == "val_loss" else val_acc
                    if best_score is None or score > best_score + min_delta:
                        best_score, bad_epochs = score, 0
                        best_params = (self.W.copy(), self.b.copy())
                        self.best_epoch_ = epoch + 1
                    else:
                        bad_epochs += 1
                        if bad_epochs >= patience:
                            self.stopped_epoch_ = epoch + 1
                            break

        if patience is not None:
            if self.stopped_epoch_ is None:
                self.stopped_epoch_ = len(self.loss_history)   # chạy hết max_epochs
            self.W, self.b = best_params                         # khôi phục trọng số tốt nhất
        return self

    def predict(self, X):
        logits = X @ self.W + self.b
        return self.classes_[np.argmax(logits, axis=1)]
