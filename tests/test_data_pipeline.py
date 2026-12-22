"""Unit tests cho pipeline du lieu va tien xu ly (TV1).

Chay tu thu muc goc repository:
    python -m pytest tests/ -v
"""
from pathlib import Path

import numpy as np

from src import config
from src.dataset import (
    load_dataset,
    load_processed_artifacts,
    save_processed_artifacts,
    split_indices,
)
from src.preprocessing import histogram_equalization, preprocess_images


def test_config_constants():
    assert config.SEED == 42
    assert config.DATASET == "orl"
    assert config.IMG_SIZE == (64, 64)
    assert config.N_FOLDS == 5


def test_preprocess_rgb_resize_and_flatten():
    rng = np.random.default_rng(0)
    # Tao 4 anh RGB kich thuoc (40, 60, 3) voi tuong phan thap
    imgs = rng.integers(80, 130, size=(4, 40, 60, 3), dtype=np.uint8)

    out_2d = preprocess_images(imgs, size=(32, 48), equalize=True, flatten=False)
    assert out_2d.shape == (4, 32, 48)
    assert out_2d.dtype == np.float64
    assert out_2d.min() >= 0.0 and out_2d.max() <= 1.0

    out_flat = preprocess_images(imgs, size=(32, 48), equalize=True, flatten=True)
    assert out_flat.shape == (4, 32 * 48)
    assert out_flat.dtype == np.float64
    np.testing.assert_allclose(out_flat, out_2d.reshape(4, -1))


def test_histogram_equalization_contrast_and_constant_edge_case():
    # Anh dai hep [90, 110] phai duoc keo gian do lech chuan sau Histogram Equalization
    low_contrast = np.tile(np.linspace(90, 110, 64, dtype=np.uint8), (64, 1))
    eq = histogram_equalization(low_contrast)
    assert eq.dtype == np.float64
    assert eq.min() >= 0.0 and eq.max() <= 1.0
    assert eq.std() > (low_contrast.astype(np.float64) / 255.0).std()

    # Edge case: anh hang so khong gay chia cho 0 hoac NaN
    const_img = np.full((16, 16), 128, dtype=np.uint8)
    eq_const = histogram_equalization(const_img)
    assert np.all(np.isfinite(eq_const))
    assert eq_const.min() >= 0.0 and eq_const.max() <= 1.0


def test_split_indices_stratified_and_no_leakage():
    y = np.repeat(np.arange(40), 10)
    train_idx, test_idx = split_indices(y, test_ratio=0.2, seed=42)

    assert len(train_idx) == 320
    assert len(test_idx) == 80
    assert np.intersect1d(train_idx, test_idx).size == 0
    assert np.array_equal(np.sort(np.concatenate([train_idx, test_idx])), np.arange(400))

    # Moi lop phai co dung 8 train va 2 test
    assert np.all(np.bincount(y[train_idx], minlength=40) == 8)
    assert np.all(np.bincount(y[test_idx], minlength=40) == 2)

    # Kiem tra tinh tai lap theo seed
    tr2, te2 = split_indices(y, test_ratio=0.2, seed=42)
    np.testing.assert_array_equal(train_idx, tr2)
    np.testing.assert_array_equal(test_idx, te2)


def test_save_and_load_artifacts(tmp_path):
    X = np.linspace(0.0, 1.0, 20).reshape(5, 4)
    imgs = X.reshape(5, 2, 2)
    y = np.array([0, 0, 1, 1, 2])
    tr = np.array([0, 2, 4])
    te = np.array([1, 3])

    save_processed_artifacts(X, imgs, y, tr, te, artifacts_dir=tmp_path)
    loaded = load_processed_artifacts(artifacts_dir=tmp_path)

    np.testing.assert_allclose(loaded["X"], X)
    np.testing.assert_allclose(loaded["images_preprocessed"], imgs)
    np.testing.assert_array_equal(loaded["y"], y)
    np.testing.assert_array_equal(loaded["train_idx"], tr)
    np.testing.assert_array_equal(loaded["test_idx"], te)


def test_sample_dataset_end_to_end():
    sample_dir = Path(config.DATA_SAMPLE_DIR)
    assert sample_dir.exists(), "data/sample phải tồn tại (chạy python -m src.run_eda_tv1)"

    images, y = load_dataset(sample_dir, auto_download=False)
    assert images.shape == (50, 64, 64)
    assert y.shape == (50,)
    assert len(np.unique(y)) == 5

    imgs_eq = preprocess_images(images, size=config.IMG_SIZE, equalize=True, flatten=False)
    X = preprocess_images(images, size=config.IMG_SIZE, equalize=True, flatten=True)
    assert imgs_eq.shape == (50, 64, 64)
    assert X.shape == (50, 4096)
    assert X.dtype == np.float64
    assert X.min() >= 0.0 and X.max() <= 1.0

    train_idx, test_idx = split_indices(y, test_ratio=0.2, seed=config.SEED)
    assert len(train_idx) == 40 and len(test_idx) == 10
    assert np.intersect1d(train_idx, test_idx).size == 0


def test_align_faces_recovers_known_shifts():
    from src.preprocessing import _translate, align_faces

    rng = np.random.default_rng(0)
    base = np.zeros((64, 64))
    base[20:44, 22:42] = 200.0       # Vung khuon mat gia lap
    base[28:34, 26:30] = 50.0        # Mat trai
    base[28:34, 34:38] = 50.0        # Mat phai
    base += rng.normal(0, 3, base.shape)
    true_shifts = [(0, 0), (3, -4), (-2, 5), (4, 2), (-3, -3)]
    imgs = np.stack([_translate(base, dy, dx) for dy, dx in true_shifts])

    aligned, shifts = align_faces(imgs, n_iter=3, max_shift=6, return_shifts=True)
    # Sau can chinh cac anh phai trung nhau: do lech chuan tung pixel giam manh
    assert aligned.std(axis=0).mean() < 0.1 * imgs.std(axis=0).mean()
    # Do dich tim duoc la nghich dao do dich that (sai khac mot hang so chung do reference la anh trung binh)
    est = shifts + np.array(true_shifts)
    assert np.all(est == est[0])


def test_preprocess_align_flag_keeps_shape_and_range():
    rng = np.random.default_rng(1)
    imgs = rng.integers(0, 256, size=(6, 32, 32), dtype=np.uint8)
    out = preprocess_images(imgs, size=(32, 32), equalize=True, flatten=False, align=True)
    assert out.shape == (6, 32, 32)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_dark_uint8_image_is_not_misread_as_unit_range():
    # Luu y: anh uint8 chi co gia tri 0/1 la anh toi (thang 0..255), khong phai thang [0, 1]
    dark = np.zeros((16, 16), dtype=np.uint8)
    dark[:, 8:] = 1
    out = preprocess_images(dark[None], equalize=False, flatten=False)
    assert out.max() <= 1.0 / 255.0 + 1e-12


def test_aligner_reference_ignores_test_images():
    """Reference chi uoc luong tu anh fit: doi anh test khong lam doi ket qua cua anh train."""
    from src.preprocessing import FaceAligner

    rng = np.random.default_rng(2)
    imgs = rng.uniform(0, 255, size=(12, 32, 32))
    fit_idx = np.arange(8)
    a1 = preprocess_images(imgs, equalize=True, flatten=False, align=True, align_fit_idx=fit_idx)
    changed = imgs.copy()
    changed[8:] = rng.uniform(0, 255, size=(4, 32, 32))      # Thay toan bo anh test
    a2 = preprocess_images(changed, equalize=True, flatten=False, align=True, align_fit_idx=fit_idx)
    np.testing.assert_array_equal(a1[:8], a2[:8])
    # FaceAligner phai bao loi neu goi transform truoc fit
    try:
        FaceAligner().transform(imgs)
        assert False
    except RuntimeError:
        pass


def test_preprocess_with_config_follows_config():
    from src import config
    from src.preprocessing import preprocess_with_config

    rng = np.random.default_rng(3)
    imgs = rng.integers(0, 256, size=(5, 64, 64), dtype=np.uint8)
    out = preprocess_with_config(imgs, fit_idx=np.arange(3), flatten=False)
    ref = preprocess_images(imgs, size=config.IMG_SIZE, equalize=True, flatten=False,
                            align=config.ALIGN_FACES, align_iters=config.ALIGN_ITERS,
                            align_max_shift=config.ALIGN_MAX_SHIFT, align_fit_idx=np.arange(3))
    np.testing.assert_array_equal(out, ref)


def test_best_shift_and_aligner_edge_cases():
    import pytest
    from src.preprocessing import FaceAligner, _best_shift

    # Anh hang so / reference hang so phai tra (0, 0), khong bi day sang (-max_shift, -max_shift)
    flat = np.full((16, 16), 128.0)
    rng = np.random.default_rng(10)
    textured = rng.uniform(0, 255, size=(16, 16))
    assert _best_shift(flat, textured, max_shift=6) == (0, 0)
    assert _best_shift(textured, flat, max_shift=6) == (0, 0)

    # max_shift >= h khong duoc gay aliasing chon (-h, -w) tren hai anh giong het nhau
    small = rng.uniform(0, 255, size=(8, 8))
    assert _best_shift(small, small, max_shift=8) == (0, 0)

    with pytest.raises(ValueError):
        FaceAligner().fit(np.empty((0, 16, 16)))

    # n_bins != 256 khong bi overflow hay sai thang
    eq64 = histogram_equalization(rng.integers(0, 256, size=(16, 16), dtype=np.uint8), n_bins=64)
    assert eq64.dtype == np.float64 and eq64.min() >= 0.0 and eq64.max() <= 1.0


def test_histogram_equalization_rejects_non_2d():
    import pytest

    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        histogram_equalization(rgb)


def test_create_sample_dataset_cleans_extra_subjects(tmp_path):
    from PIL import Image
    from src.dataset import create_sample_dataset

    raw_dir = tmp_path / "raw"
    sample_dir = tmp_path / "sample"
    sample_dir.mkdir(parents=True)
    gitkeep = sample_dir / ".gitkeep"
    gitkeep.write_text("", encoding="utf-8")

    for i in range(1, 5):
        subj = raw_dir / f"s{i}"
        subj.mkdir(parents=True)
        Image.fromarray(np.full((8, 8), i * 20, dtype=np.uint8), mode="L").save(subj / "1.png")

    create_sample_dataset(raw_dir, sample_dir, n_subjects=4)
    assert sorted(p.name for p in sample_dir.iterdir() if p.is_dir()) == ["s1", "s2", "s3", "s4"]

    create_sample_dataset(raw_dir, sample_dir, n_subjects=2)
    assert sorted(p.name for p in sample_dir.iterdir() if p.is_dir()) == ["s1", "s2"]
    assert gitkeep.exists()
