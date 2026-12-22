"""Tai dataset, chia tap va luu/tai artifacts (TV1).

Quy uoc giao dien dung chung cho ca nhom (TV1 -> TV2, TV3):
- images: mang (n, h, w), anh xam
- y: mang (n,), nhan nguyen 0..K-1
- train_idx, test_idx luu thanh .npy de moi module dung chung mot cach chia tap
"""

from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".pgm", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _natural_sort_key(text: str) -> list[int | str]:
    """Tao khoa sap xep tu nhien de 's2' dung truoc 's10' thay vi sap xep theo chuoi."""
    parts = re.split(r"(\d+)", text)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _list_subject_dirs(root: Path) -> list[Path]:
    """Liet ke cac thu muc con dai dien cho tung nguoi theo thu tu tu nhien."""
    if not root.exists():
        return []
    dirs = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]
    valid_dirs = [
        d for d in dirs
        if any(f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS for f in d.iterdir())
    ]
    return sorted(valid_dirs, key=lambda p: _natural_sort_key(p.name))


def download_orl_dataset(data_dir="data/raw"):
    """Tai tap Olivetti/ORL (40 nguoi x 10 anh 64x64) va luu thanh anh PNG theo thu muc s1..s40."""
    from sklearn.datasets import fetch_olivetti_faces

    target_root = Path(data_dir)
    target_root.mkdir(parents=True, exist_ok=True)

    dataset = fetch_olivetti_faces(data_home=str(target_root.parent / ".sklearn_cache"), shuffle=False)
    images = dataset.images   # (400, 64, 64), float32 in [0, 1]
    targets = dataset.target  # (400,), int in 0..39

    per_subject_count: dict[int, int] = {}
    for img, label in zip(images, targets):
        label_int = int(label)
        per_subject_count[label_int] = per_subject_count.get(label_int, 0) + 1
        img_idx = per_subject_count[label_int]

        subject_dir = target_root / f"s{label_int + 1}"
        subject_dir.mkdir(parents=True, exist_ok=True)

        img_uint8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(img_uint8, mode="L").save(subject_dir / f"{img_idx}.png")

    return target_root


def create_sample_dataset(raw_dir="data/raw", sample_dir="data/sample", n_subjects=5):
    """Tao tap du lieu mau gom n_subjects nguoi dau tien vao data/sample/ de tai lap."""
    raw_root = Path(raw_dir)
    sample_root = Path(sample_dir)
    subject_dirs = _list_subject_dirs(raw_root)
    if not subject_dirs:
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh trong {raw_root}")

    sample_root.mkdir(parents=True, exist_ok=True)
    selected = subject_dirs[:n_subjects]
    selected_names = {d.name for d in selected}
    for existing in _list_subject_dirs(sample_root):
        if existing.name not in selected_names:
            shutil.rmtree(existing)
    for subj_dir in selected:
        dest_dir = sample_root / subj_dir.name
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(
            [f for f in subj_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS],
            key=lambda p: _natural_sort_key(p.name),
        )
        for img_file in files:
            shutil.copy2(img_file, dest_dir / img_file.name)

    return sample_root


def load_dataset(data_dir="data/raw", auto_download=True):
    """Doc dataset anh khuon mat theo cau truc thu muc tung nguoi, tra ve images (n, h, w) va y (n,)."""
    root = Path(data_dir)
    subject_dirs = _list_subject_dirs(root)

    if not subject_dirs:
        if not auto_download:
            raise FileNotFoundError(f"Không tìm thấy dữ liệu ảnh hợp lệ tại '{root}'.")
        download_orl_dataset(root)
        subject_dirs = _list_subject_dirs(root)
        if not subject_dirs:
            raise RuntimeError(f"Đã tải dataset nhưng không đọc được thư mục ảnh tại '{root}'.")

    images_list = []
    labels_list = []

    for label_idx, subj_dir in enumerate(subject_dirs):
        img_files = sorted(
            [f for f in subj_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS],
            key=lambda p: _natural_sort_key(p.name),
        )
        for img_path in img_files:
            with Image.open(img_path) as img:
                gray = img.convert("L")
                images_list.append(np.asarray(gray, dtype=np.uint8))
                labels_list.append(label_idx)

    images = np.stack(images_list, axis=0)
    y = np.asarray(labels_list, dtype=np.int64)
    return images, y


def split_indices(y, test_ratio=0.2, seed=42):
    """Chia train/test Stratified theo tung lop chi dung numpy.random.default_rng.

    Tra ve (train_idx, test_idx) kieu np.int64 da duoc xao tron ngau nhien.
    """
    y_arr = np.asarray(y)
    if y_arr.ndim != 1 or y_arr.size == 0:
        raise ValueError("y phải là mảng 1 chiều không rỗng.")
    if not (0.0 < test_ratio < 1.0):
        raise ValueError("test_ratio phải nằm trong khoảng (0, 1).")

    rng = np.random.default_rng(seed)
    train_parts = []
    test_parts = []

    for cls in np.unique(y_arr):
        cls_idx = np.where(y_arr == cls)[0]
        perm = rng.permutation(cls_idx)
        n_cls = len(perm)
        if n_cls < 2:
            raise ValueError(f"Lớp {cls} chỉ có {n_cls} mẫu, không thể chia cả train và test.")

        n_test = int(round(n_cls * test_ratio))
        n_test = max(1, min(n_cls - 1, n_test))

        test_parts.append(perm[:n_test])
        train_parts.append(perm[n_test:])

    train_idx = rng.permutation(np.concatenate(train_parts)).astype(np.int64)
    test_idx = rng.permutation(np.concatenate(test_parts)).astype(np.int64)
    return train_idx, test_idx


def save_processed_artifacts(X, images_preprocessed, y, train_idx, test_idx, artifacts_dir="artifacts"):
    """Luu X, images_preprocessed, y, train_idx, test_idx thanh cac file .npy dung chung cho TV2, TV3."""
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "X": np.asarray(X, dtype=np.float64),
        "images_preprocessed": np.asarray(images_preprocessed, dtype=np.float64),
        "y": np.asarray(y, dtype=np.int64),
        "train_idx": np.asarray(train_idx, dtype=np.int64),
        "test_idx": np.asarray(test_idx, dtype=np.int64),
    }

    paths = {}
    for name, arr in payload.items():
        file_path = out_dir / f"{name}.npy"
        np.save(file_path, arr)
        paths[name] = file_path
    return paths


def load_processed_artifacts(artifacts_dir="artifacts"):
    """Doc lai cac mang .npy da luu trong artifacts_dir."""
    in_dir = Path(artifacts_dir)
    names = ("X", "images_preprocessed", "y", "train_idx", "test_idx")
    return {name: np.load(in_dir / f"{name}.npy") for name in names}
