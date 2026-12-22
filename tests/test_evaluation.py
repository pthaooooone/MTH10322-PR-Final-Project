"""Unit tests cho src/evaluation.py (TV1).

Chay tu thu muc goc repository:
    python -m pytest tests/ -v
"""
import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score as sk_adjusted_rand_score
from sklearn.metrics import rand_score as sk_rand_score
from sklearn.metrics import silhouette_score as sk_silhouette_score

from src.evaluation import (
    adjusted_rand_index,
    compute_accuracy,
    compute_classification_metrics,
    compute_confusion_matrix,
    purity_score,
    rand_index,
    silhouette_score,
    stratified_kfold_indices,
)


def test_confusion_matrix():
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 1, 0])
    cm = compute_confusion_matrix(y_true, y_pred)  # So lop suy ra tu nhan
    np.testing.assert_array_equal(cm, [[1, 1, 0], [0, 2, 0], [1, 0, 0]])


def test_perfect_prediction():
    y = np.array([0, 1, 2, 1, 0])
    m = compute_classification_metrics(y, y)
    assert m["accuracy"] == 1.0
    assert m["f1_macro"] == 1.0


def test_stratified_kfold_balanced_and_disjoint():
    # 40 lop x 8 mau/lop (320 mau) voi 5 fold: 8 khong chia het cho 5
    y = np.repeat(np.arange(40), 8)
    splits = stratified_kfold_indices(y, n_folds=5, seed=42)
    assert len(splits) == 5

    all_val = []
    fold_sizes = []
    for train_idx, val_idx in splits:
        assert np.intersect1d(train_idx, val_idx).size == 0
        assert np.array_equal(np.sort(np.concatenate([train_idx, val_idx])), np.arange(len(y)))
        fold_sizes.append(len(val_idx))
        all_val.append(val_idx)

        # Moi lop trong val phai co it nhat 1 mau va nhieu nhat 2 mau (8 / 5 = 1 du 3)
        val_counts = np.bincount(y[val_idx], minlength=40)
        assert np.all((val_counts >= 1) & (val_counts <= 2))

    # Cac fold co kich thuoc chenh lech toi da 1 (320 / 5 = 64 deu nhau)
    assert max(fold_sizes) - min(fold_sizes) <= 1
    assert np.array_equal(np.sort(np.concatenate(all_val)), np.arange(len(y)))


def test_stratified_kfold_reproducible():
    y = np.repeat(np.arange(10), 10)
    s1 = stratified_kfold_indices(y, n_folds=5, seed=42)
    s2 = stratified_kfold_indices(y, n_folds=5, seed=42)
    for (tr1, va1), (tr2, va2) in zip(s1, s2):
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(va1, va2)


def test_silhouette_matches_sklearn():
    rng = np.random.default_rng(123)
    # 1. Cac cum tach biet o chieu cao (mo phong khong gian khuon mat)
    centers = rng.normal(0, 5.0, size=(4, 50))
    X_sep = np.vstack([c + rng.normal(0, 0.3, size=(15, 50)) for c in centers])
    labels_sep = np.repeat(np.arange(4), 15)
    assert np.isclose(
        silhouette_score(X_sep, labels_sep),
        sk_silhouette_score(X_sep, labels_sep),
        atol=1e-6,
    )

    # 2. Cum ngau nhien chong lan
    X_rand = rng.normal(0, 1.0, size=(80, 12))
    labels_rand = rng.integers(0, 5, size=80)
    assert np.isclose(
        silhouette_score(X_rand, labels_rand),
        sk_silhouette_score(X_rand, labels_rand),
        atol=1e-6,
    )

    # 3. Cum co singleton (cum chi co 1 diem)
    X_sing = np.vstack([X_sep[:10], np.array([[100.0] * 50])])
    labels_sing = np.array([0] * 5 + [1] * 5 + [2])
    assert np.isclose(
        silhouette_score(X_sing, labels_sing),
        sk_silhouette_score(X_sing, labels_sing),
        atol=1e-6,
    )


def test_silhouette_edge_cases():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    # Chi co 1 cum
    assert silhouette_score(X, np.array([0, 0, 0])) == 0.0
    # Moi diem la 1 cum rieng
    assert silhouette_score(X, np.array([0, 1, 2])) == 0.0


def test_rand_index_matches_sklearn():
    rng = np.random.default_rng(7)
    cases = [
        # Khop hoan toan & hoan vi ten cum
        (np.array([0, 0, 1, 1, 2, 2]), np.array([2, 2, 0, 0, 1, 1])),
        # So cum khac so lop, co nhan am (-1)
        (np.array([0, 0, 0, 1, 1, 2, 2, 2]), np.array([-1, 0, 0, 1, 5, 5, 5, -1])),
        # Ngau nhien kich thuoc vua
        (rng.integers(0, 10, size=200), rng.integers(0, 8, size=200)),
        # Edge case n = 1
        (np.array([0]), np.array([3])),
    ]
    for y_true, labels in cases:
        ours = rand_index(y_true, labels)
        ref = sk_rand_score(y_true, labels)
        assert np.isclose(ours, ref, atol=1e-6)


def test_purity_score():
    # Khop hoan toan (hoan vi nhan cum)
    y_true = np.array([0, 0, 1, 1, 2, 2])
    assert np.isclose(purity_score(y_true, np.array([2, 2, 0, 0, 1, 1])), 1.0)

    # Tong max theo cum = 5 + 4 + 3 = 12 tren 17 mau
    y_t = np.array([0] * 5 + [1] + [1] * 4 + [0, 2] + [2] * 3 + [0] * 2)
    lbl = np.array([0] * 6 + [1] * 6 + [2] * 5)
    assert np.isclose(purity_score(y_t, lbl), 12.0 / 17.0, atol=1e-6)

    # Moi diem la 1 cum -> purity = 1.0
    assert np.isclose(purity_score(y_t, np.arange(len(y_t))), 1.0)

    # Tat ca vao 1 cum -> purity = ti le lop da so
    assert np.isclose(purity_score(y_t, np.zeros(len(y_t), dtype=int)), 8.0 / 17.0, atol=1e-6)


def test_cross_val_metrics_runs_and_is_consistent():
    from src.evaluation import cross_val_metrics

    class NearestCentroid:
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            self.centroids_ = np.stack([X[y == c].mean(axis=0) for c in self.classes_])
            return self

        def predict(self, X):
            d = ((X[:, None, :] - self.centroids_[None]) ** 2).sum(-1)
            return self.classes_[d.argmin(axis=1)]

    rng = np.random.default_rng(0)
    centers = rng.normal(0, 6.0, size=(5, 8))
    y = np.repeat(np.arange(5), 10)
    X = centers[y] + rng.normal(0, 0.5, size=(50, 8))
    res = cross_val_metrics(NearestCentroid, X, y, n_folds=5, seed=42)
    assert len(res["accuracy_folds"]) == 5
    assert res["accuracy_mean"] > 0.95
    assert abs(res["accuracy_mean"] - np.mean(res["accuracy_folds"])) < 1e-12


def test_confusion_matrix_fixed_n_classes_when_fold_misses_last_class():
    y_true = np.array([0, 1, 1])
    y_pred = np.array([0, 1, 0])
    cm = compute_confusion_matrix(y_true, y_pred, n_classes=4)
    assert cm.shape == (4, 4)


def test_cross_val_confusion_matrix_sums_to_n_and_diagonal_is_correct():
    from src.evaluation import cross_val_metrics

    class NearestCentroid:
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            self.centroids_ = np.stack([X[y == c].mean(axis=0) for c in self.classes_])
            return self

        def predict(self, X):
            d = ((X[:, None, :] - self.centroids_[None]) ** 2).sum(-1)
            return self.classes_[d.argmin(axis=1)]

    rng = np.random.default_rng(7)
    centers = rng.normal(0, 8.0, size=(4, 6))
    y = np.repeat(np.arange(4), 10)
    X = centers[y] + rng.normal(0, 0.3, size=(40, 6))

    res = cross_val_metrics(NearestCentroid, X, y, n_folds=5, seed=0)
    cm = res["confusion_matrix"]
    assert cm.shape == (4, 4) and cm.sum() == len(y)
    np.testing.assert_array_equal(cm.sum(axis=1), np.bincount(y))  # Moi mau dung 1 lan o validation
    np.testing.assert_array_equal(np.diag(cm), np.bincount(y))    # Cac cum tach ro nen dung 100%
    assert abs(np.trace(cm) / cm.sum() - res["accuracy_mean"]) < 1e-12
    assert abs(res["f1_macro_oof"] - 1.0) < 1e-12
    assert "precision_macro_mean" in res and "recall_macro_mean" in res


def test_macro_f1_ignores_class_absent_everywhere_like_sklearn():
    from sklearn.metrics import f1_score, precision_score, recall_score

    y_true = np.array([0, 0, 1, 1, 3, 3])
    y_pred = np.array([0, 1, 1, 1, 3, 0])           # Lop 2 vang ca hai phia
    m = compute_classification_metrics(y_true, y_pred, n_classes=4)
    assert abs(m["f1_macro"] - f1_score(y_true, y_pred, average="macro")) < 1e-12
    assert abs(m["precision_macro"] - precision_score(y_true, y_pred, average="macro")) < 1e-12
    assert abs(m["recall_macro"] - recall_score(y_true, y_pred, average="macro")) < 1e-12


def test_classification_metrics_matches_sklearn_multiclass():
    from sklearn.metrics import f1_score, precision_score, recall_score

    rng = np.random.default_rng(99)
    y_true = rng.integers(0, 40, size=200)
    y_pred = rng.integers(0, 40, size=200)
    # Bao dam co lop xuat hien trong y_true nhung khong bao gio duoc du doan
    y_pred[y_pred == 39] = 0
    m = compute_classification_metrics(y_true, y_pred, n_classes=40)
    assert abs(m["accuracy"] - compute_accuracy(y_true, y_pred)) < 1e-12
    assert abs(m["precision_macro"] - precision_score(y_true, y_pred, average="macro", zero_division=0)) < 1e-12
    assert abs(m["recall_macro"] - recall_score(y_true, y_pred, average="macro", zero_division=0)) < 1e-12
    assert abs(m["f1_macro"] - f1_score(y_true, y_pred, average="macro", zero_division=0)) < 1e-12


def test_adjusted_rand_index_matches_sklearn():
    rng = np.random.default_rng(42)
    cases = [
        (np.array([0, 0, 1, 1, 2, 2]), np.array([2, 2, 0, 0, 1, 1])),
        (np.array([0, 0, 0, 1, 1, 2, 2, 2]), np.array([-1, 0, 0, 1, 5, 5, 5, -1])),
        (np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0])),
        (np.array([0, 0, 1, 1]), np.array([0, 1, 2, 3])),
        (np.array([0]), np.array([3])),
    ]
    for y_true, labels in cases:
        assert np.isclose(adjusted_rand_index(y_true, labels), sk_adjusted_rand_score(y_true, labels), atol=1e-6)

    # Kiem chung hien tuong 40 lop tren ORL: phan cum ngau nhien co RI > 0.9 nhung ARI ~ 0
    y_orl = np.repeat(np.arange(40), 10)
    rand_labels = rng.integers(0, 40, size=400)
    ri = rand_index(y_orl, rand_labels)
    ari = adjusted_rand_index(y_orl, rand_labels)
    assert np.isclose(ari, sk_adjusted_rand_score(y_orl, rand_labels), atol=1e-6)
    assert ri > 0.9 and abs(ari) < 0.05


def test_evaluation_input_validation():
    from src.evaluation import cross_val_metrics

    with pytest.raises(ValueError):
        compute_confusion_matrix(np.array([0, 1]), np.array([0]))
    with pytest.raises(ValueError):
        compute_confusion_matrix(np.array([-1, 0]), np.array([0, 0]))
    with pytest.raises(ValueError):
        compute_accuracy(np.array([0, 1]), np.array([[0], [1]]))
    with pytest.raises(ValueError):
        silhouette_score(np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0], [1]]))
    with pytest.raises(ValueError):
        silhouette_score(np.array([[np.nan, 1.0], [1.0, 0.0]]), np.array([0, 1]))
    with pytest.raises(ValueError):
        cross_val_metrics(lambda: None, np.zeros((5, 2)), np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError):
        cross_val_metrics(lambda: None, np.zeros((3, 2)), np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError):
        cross_val_metrics(lambda: None, np.zeros((0, 2)), np.array([], dtype=int))
