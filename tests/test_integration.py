"""Kiem thu tich hop end-to-end: dataset (TV1) -> tien xu ly (TV1) -> FeaturePipeline + phan lop (TV2) -> evaluation (TV1)."""
import numpy as np
import pytest

from src import config
from src.dataset import load_dataset, split_indices
from src.preprocessing import preprocess_with_config
from src.evaluation import compute_classification_metrics, cross_val_metrics
from src.models.knn import KNN
from src.models.softmax_regression import SoftmaxRegression
from src.pipeline import PipelineClassifier, STREAMS


@pytest.fixture(scope="module")
def data():
    try:
        images, y = load_dataset(config.DATA_SAMPLE_DIR, auto_download=False)
    except FileNotFoundError:
        pytest.skip("Chưa có data/sample")
    tr, te = split_indices(y, config.TEST_RATIO, config.SEED)
    X = preprocess_with_config(images, fit_idx=tr, flatten=True)
    return X, y, tr, te


def test_interface(data):
    X, y, _, _ = data
    h, w = config.IMG_SIZE
    assert X.shape == (len(y), h * w) and X.dtype == np.float64
    assert 0.0 <= X.min() and X.max() <= 1.0
    assert y.dtype.kind == "i" and set(y) == set(range(y.max() + 1))


@pytest.mark.parametrize("stream", STREAMS)
def test_streams_with_knn_and_metrics(data, stream):
    X, y, tr, te = data
    model = PipelineClassifier(lambda: KNN(1), stream, config.IMG_SIZE).fit(X[tr], y[tr])
    m = compute_classification_metrics(y[te], model.predict(X[te]), n_classes=int(y.max()) + 1)
    assert m["accuracy"] > 0.8


def test_cross_validation_no_crash(data):
    X, y, _, _ = data
    make = lambda: PipelineClassifier(lambda: SoftmaxRegression(lr=0.5, max_epochs=30, batch_size=16),
                                      "pca", config.IMG_SIZE, n_pca=20)
    r = cross_val_metrics(make, X, y, n_folds=2, seed=config.SEED)
    assert 0.0 <= r["accuracy_mean"] <= 1.0 and r["confusion_matrix"].sum() == len(y)
