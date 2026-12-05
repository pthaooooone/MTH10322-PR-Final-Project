"""Độ đo đánh giá cho đồ án cuối kỳ (TV1).

Phần phân lớp (confusion matrix, accuracy, precision/recall/F1 macro): tái sử dụng từ đồ án
giữa kỳ của nhóm, đổi số lớp từ cố định 10 sang suy ra từ nhãn. Cần ghi rõ nguồn này trong báo cáo.
Phần phân cụm (silhouette, Rand Index, Adjusted Rand Index, purity) và cross-validation: tự cài đặt bằng numpy,
đối chiếu với scikit-learn trong tests/test_evaluation.py.
"""
import numpy as np


def compute_confusion_matrix(y_true, y_pred, n_classes=None):
    """
    Tính ma trận nhầm lẫn C kích thước (n_classes, n_classes).
    Hàng i: nhãn thực tế, Cột j: nhãn dự đoán.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 1 or y_pred.ndim != 1 or y_true.shape != y_pred.shape:
        raise ValueError("y_true và y_pred phải là mảng 1 chiều cùng kích thước.")
    if y_true.size == 0:
        if n_classes is None:
            raise ValueError("Không thể suy ra n_classes từ mảng rỗng.")
        return np.zeros((n_classes, n_classes), dtype=int)

    if np.min(y_true) < 0 or np.min(y_pred) < 0:
        raise ValueError("Nhãn lớp phải là số nguyên không âm (0..K-1).")

    max_label = int(max(np.max(y_true), np.max(y_pred)))
    if n_classes is None:
        n_classes = max_label + 1  # nhãn là 0..K-1
        # Khi gọi trong cross-validation hãy truyền n_classes cố định, nếu không một fold
        # thiếu lớp cuối sẽ cho ma trận nhầm lẫn có kích thước khác các fold còn lại.
    elif max_label >= n_classes:
        raise ValueError(f"Nhãn lớn nhất ({max_label}) vượt quá n_classes={n_classes}.")

    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def compute_accuracy(y_true, y_pred):
    """Accuracy = Số mẫu dự đoán đúng / Tổng số mẫu"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 1 or y_pred.ndim != 1 or y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true và y_pred phải là mảng 1 chiều cùng kích thước và không rỗng.")
    return float(np.mean(y_true == y_pred))


def _macro_metrics_from_cm(cm):
    """Tính precision_macro, recall_macro, f1_macro từ ma trận nhầm lẫn."""
    n_classes = cm.shape[0]
    precisions = []
    recalls = []
    f1s = []

    for k in range(n_classes):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        # Lớp vắng cả trong nhãn thật lẫn dự đoán (ví dụ một fold thiếu hẳn lớp k) không có
        # thông tin để đánh giá: bỏ khỏi trung bình macro, giống scikit-learn (labels = hợp nhãn có mặt).
        if tp + fp + fn == 0:
            continue

        prec_k = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_k = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_k = 2 * (prec_k * rec_k) / (prec_k + rec_k) if (prec_k + rec_k) > 0 else 0.0

        precisions.append(prec_k)
        recalls.append(rec_k)
        f1s.append(f1_k)

    if not f1s:
        return 0.0, 0.0, 0.0
    return float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1s))


def compute_classification_metrics(y_true, y_pred, n_classes=None):
    """
    Tính Precision, Recall, F1 theo chuẩn Macro Average (trọng số các lớp bằng nhau).
    """
    cm = compute_confusion_matrix(y_true, y_pred, n_classes)
    acc = compute_accuracy(y_true, y_pred)
    prec_macro, rec_macro, f1_macro = _macro_metrics_from_cm(cm)

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "confusion_matrix": cm,
    }


def stratified_kfold_indices(y, n_folds=5, seed=42):
    """Chia n_folds fold giữ đều tỉ lệ các lớp, trả về list gồm n_folds tuple (train_idx, val_idx)."""
    y_arr = np.asarray(y)
    if y_arr.ndim != 1 or y_arr.size == 0:
        raise ValueError("y phải là mảng 1 chiều không rỗng.")
    if n_folds < 2 or n_folds > y_arr.size:
        raise ValueError(f"n_folds={n_folds} không hợp lệ cho {y_arr.size} mẫu.")

    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_folds)]

    # Duy trì fold_offset liên tục qua các lớp để tổng kích thước các fold lệch nhau tối đa 1
    fold_offset = 0
    for cls in np.unique(y_arr):
        cls_idx = rng.permutation(np.where(y_arr == cls)[0])
        for i, idx in enumerate(cls_idx):
            folds[(fold_offset + i) % n_folds].append(int(idx))
        fold_offset = (fold_offset + len(cls_idx)) % n_folds

    fold_arrays = [np.asarray(f, dtype=np.int64) for f in folds]
    splits = []
    for k in range(n_folds):
        val_idx = fold_arrays[k]
        train_parts = [fold_arrays[j] for j in range(n_folds) if j != k]
        train_idx = np.concatenate(train_parts).astype(np.int64)
        splits.append((train_idx, val_idx))
    return splits


def cross_val_metrics(make_model, X, y, n_folds=5, seed=42, n_classes=None):
    """Stratified k-fold cross-validation cho bộ phân lớp có fit(X, y) và predict(X).

    make_model: hàm không đối số trả về một mô hình MỚI cho mỗi fold. Với PCA/LDA hãy bọc
    cả bước giảm chiều và bộ phân lớp trong cùng một đối tượng (fit PCA/LDA chỉ trên phần
    train của fold) để không rò rỉ thông tin từ phần validation.

    Trả về dict: accuracy_folds, f1_macro_folds, accuracy_mean/std, precision_macro_mean/std,
    recall_macro_mean/std, f1_macro_mean/std (ddof=0), f1_macro_oof và confusion_matrix cộng dồn.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    if n_classes is None:
        n_classes = int(y.max()) + 1
    acc_folds, prec_folds, rec_folds, f1_folds = [], [], [], []
    cm_total = np.zeros((n_classes, n_classes), dtype=np.int64)
    for train_idx, val_idx in stratified_kfold_indices(y, n_folds=n_folds, seed=seed):
        model = make_model()
        model.fit(X[train_idx], y[train_idx])
        y_pred = model.predict(X[val_idx])
        m = compute_classification_metrics(y[val_idx], y_pred, n_classes=n_classes)
        acc_folds.append(float(m["accuracy"]))
        prec_folds.append(float(m["precision_macro"]))
        rec_folds.append(float(m["recall_macro"]))
        f1_folds.append(float(m["f1_macro"]))
        cm_total += m["confusion_matrix"]
    _, _, f1_oof = _macro_metrics_from_cm(cm_total)
    return {
        "accuracy_folds": acc_folds,
        "f1_macro_folds": f1_folds,
        "accuracy_mean": float(np.mean(acc_folds)),
        "accuracy_std": float(np.std(acc_folds)),
        "precision_macro_mean": float(np.mean(prec_folds)),
        "precision_macro_std": float(np.std(prec_folds)),
        "recall_macro_mean": float(np.mean(rec_folds)),
        "recall_macro_std": float(np.std(rec_folds)),
        "f1_macro_mean": float(np.mean(f1_folds)),
        "f1_macro_std": float(np.std(f1_folds)),
        "f1_macro_oof": f1_oof,
        # Cộng dồn các fold: mỗi mẫu đúng một lần ở tập validation, tổng = n mẫu. Dùng để vẽ hình.
        "confusion_matrix": cm_total,
    }


def silhouette_score(X, labels):
    """Tính hệ số Silhouette trung bình của phân cụm bằng numpy (vectorized).

    Quy ước trả về 0.0 khi n < 2, số cụm < 2 hoặc mọi điểm đều là cụm đơn lẻ (n_clusters >= n).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    labels_arr = np.asarray(labels)
    if X_arr.ndim != 2:
        raise ValueError("X phải là mảng 2 chiều (n_samples, n_features).")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X không được chứa NaN hoặc Inf.")
    if labels_arr.ndim != 1:
        raise ValueError("labels phải là mảng 1 chiều.")
    n = X_arr.shape[0]
    if labels_arr.shape[0] != n:
        raise ValueError("Số mẫu của X và labels phải bằng nhau.")

    _, inv = np.unique(labels_arr, return_inverse=True)
    n_clusters = int(inv.max()) + 1 if n > 0 else 0
    if n < 2 or n_clusters < 2 or n_clusters >= n:
        return 0.0

    # Dịch về tâm dữ liệu trước khi tính bình phương chuẩn để cải thiện ổn định số học
    X_c = X_arr - np.mean(X_arr, axis=0, keepdims=True)
    sq = np.sum(X_c * X_c, axis=1)
    dist_sq = sq[:, None] + sq[None, :] - 2.0 * (X_c @ X_c.T)
    np.maximum(dist_sq, 0.0, out=dist_sq)
    np.fill_diagonal(dist_sq, 0.0)
    dist_matrix = np.sqrt(dist_sq)

    a = np.zeros(n, dtype=np.float64)
    b = np.full(n, np.inf, dtype=np.float64)
    is_singleton = np.zeros(n, dtype=bool)

    for c in range(n_clusters):
        mask_c = inv == c
        size_c = int(np.sum(mask_c))
        sum_to_c = dist_matrix[:, mask_c].sum(axis=1)

        if size_c > 1:
            a[mask_c] = sum_to_c[mask_c] / (size_c - 1)
        else:
            is_singleton[mask_c] = True

        other_mask = ~mask_c
        b[other_mask] = np.minimum(b[other_mask], sum_to_c[other_mask] / size_c)

    denom = np.maximum(a, b)
    s = np.zeros(n, dtype=np.float64)
    valid = (~is_singleton) & (denom > 0.0)
    s[valid] = (b[valid] - a[valid]) / denom[valid]
    return float(np.mean(s))


def _contingency_matrix(y_true, labels):
    """Xây dựng ma trận đồng xuất hiện (contingency table) kích thước (n_true, n_pred)."""
    y_arr = np.asarray(y_true)
    l_arr = np.asarray(labels)
    if y_arr.shape != l_arr.shape or y_arr.ndim != 1:
        raise ValueError("y_true và labels phải là mảng 1 chiều cùng kích thước.")
    if y_arr.size == 0:
        return np.zeros((0, 0), dtype=np.int64)

    _, t_inv = np.unique(y_arr, return_inverse=True)
    _, l_inv = np.unique(l_arr, return_inverse=True)
    M = np.zeros((int(t_inv.max()) + 1, int(l_inv.max()) + 1), dtype=np.int64)
    np.add.at(M, (t_inv, l_inv), 1)
    return M


def _comb2(arr):
    return arr * (arr - 1) // 2


def rand_index(y_true, labels):
    """Tính Rand Index = (TP + TN) / C(n, 2) qua ma trận đồng xuất hiện (O(n + C*K))."""
    M = _contingency_matrix(y_true, labels)
    n = int(np.sum(M))
    if n < 2:
        return 1.0

    tp = int(np.sum(_comb2(M)))
    p_true = int(np.sum(_comb2(M.sum(axis=1))))
    p_pred = int(np.sum(_comb2(M.sum(axis=0))))
    total_pairs = n * (n - 1) // 2
    tn = total_pairs - p_true - p_pred + tp
    return float((tp + tn) / total_pairs)


def adjusted_rand_index(y_true, labels):
    """Tính Adjusted Rand Index (ARI) hiệu chỉnh theo kỳ vọng ngẫu nhiên."""
    M = _contingency_matrix(y_true, labels)
    n = int(np.sum(M))
    if n < 2:
        return 1.0

    sum_comb = int(np.sum(_comb2(M)))
    sum_comb_c = int(np.sum(_comb2(M.sum(axis=1))))
    sum_comb_k = int(np.sum(_comb2(M.sum(axis=0))))
    total_pairs = n * (n - 1) // 2

    expected = (sum_comb_c * sum_comb_k) / total_pairs
    max_index = 0.5 * (sum_comb_c + sum_comb_k)
    denom = max_index - expected
    if denom == 0.0:
        return 1.0 if sum_comb == expected else 0.0
    return float((sum_comb - expected) / denom)


def purity_score(y_true, labels):
    """Tính Purity = (1 / n) * sum_k max_j |c_k ∩ t_j|."""
    M = _contingency_matrix(y_true, labels)
    n = int(np.sum(M))
    if n == 0:
        return 0.0
    return float(np.sum(np.max(M, axis=0)) / n)
