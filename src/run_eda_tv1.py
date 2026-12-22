"""Script chay toan bo pipeline TV1: tai du lieu, tien xu ly, chia tap, luu artifacts va ve EDA.

Chay tu thu muc goc repository:
    python -m src.run_eda_tv1
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.dataset import (
    create_sample_dataset,
    load_dataset,
    save_processed_artifacts,
    split_indices,
)
from src.evaluation import stratified_kfold_indices
from src.preprocessing import FaceAligner, preprocess_images, preprocess_with_config


def _plot_sample_faces(raw_images, eq_images, y, out_path):
    """Ve luoi 3x5 so sanh anh goc, anh sau Histogram Equalization va histogram cuong do."""
    n_classes = len(np.unique(y))
    if n_classes >= 39:
        selected_classes = [0, 5, 12, 24, 38]
    else:
        selected_classes = np.linspace(0, n_classes - 1, min(5, n_classes), dtype=int).tolist()
    sample_indices = [int(np.where(y == c)[0][0]) for c in selected_classes]

    fig, axes = plt.subplots(3, 5, figsize=(14, 8.2), dpi=200)
    fig.suptitle(
        "Tiền xử lý khuôn mặt ORL: ảnh gốc, căn chỉnh + cân bằng sáng, histogram cường độ",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    for col, (cls_id, idx) in enumerate(zip(selected_classes, sample_indices)):
        raw_img = raw_images[idx].astype(np.float64) / 255.0
        eq_img = eq_images[idx]

        # Hang 0: anh goc
        ax0 = axes[0, col]
        ax0.imshow(raw_img, cmap="gray", vmin=0.0, vmax=1.0)
        ax0.set_title(f"Subject s{cls_id + 1}", fontsize=11, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])
        if col == 0:
            ax0.set_ylabel("Ảnh gốc", fontsize=11, fontweight="bold")

        # Hang 1: anh sau Histogram Equalization
        ax1 = axes[1, col]
        ax1.imshow(eq_img, cmap="gray", vmin=0.0, vmax=1.0)
        ax1.set_xticks([])
        ax1.set_yticks([])
        if col == 0:
            ax1.set_ylabel("Sau căn chỉnh + HE", fontsize=11, fontweight="bold")

        # Hang 2: histogram cuong do sang truoc/sau
        ax2 = axes[2, col]
        bins = np.linspace(0.0, 1.0, 33)
        ax2.hist(raw_img.ravel(), bins=bins, alpha=0.55, color="#4C72B0", label="Gốc", density=True)
        ax2.hist(eq_img.ravel(), bins=bins, alpha=0.55, color="#DD8452", label="Hist. Eq.", density=True)
        ax2.set_xlim(0.0, 1.0)
        ax2.set_xlabel("Cường độ [0, 1]", fontsize=9)
        ax2.tick_params(labelsize=8)
        ax2.grid(alpha=0.25, linestyle="--")
        if col == 0:
            ax2.set_ylabel("Mật độ pixel", fontsize=10, fontweight="bold")
            ax2.legend(fontsize=8, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_class_distribution(y, train_idx, test_idx, out_path):
    """Ve bieu do phan bo so luong anh train/test theo tung lop (40 nguoi)."""
    classes = np.unique(y)
    train_counts = np.array([np.sum(y[train_idx] == c) for c in classes])
    test_counts = np.array([np.sum(y[test_idx] == c) for c in classes])
    x_pos = np.arange(len(classes))

    fig, ax = plt.subplots(figsize=(14, 5.2), dpi=200)
    ax.bar(x_pos, train_counts, color="#4C72B0", label=f"Train ({len(train_idx)} ảnh, 80%)")
    ax.bar(
        x_pos,
        test_counts,
        bottom=train_counts,
        color="#DD8452",
        label=f"Test ({len(test_idx)} ảnh, 20%)",
    )

    ax.axhline(y=train_counts[0], color="#2B4C7E", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_title(
        f"Phân bố Stratified Train/Test theo từng người ({len(classes)} lớp, tổng {len(y)} ảnh)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Lớp / danh tính (Subject ID)", fontsize=11)
    ax.set_ylabel("Số lượng ảnh", fontsize=11)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"s{int(c) + 1}" for c in classes], rotation=60, fontsize=8)
    ax.set_ylim(0, max(train_counts + test_counts) + 2)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", fontsize=10, frameon=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_alignment(raw_imgs, aligned_imgs, shifts, max_shift, out_path):
    """Ve khuon mat trung binh truoc/sau can chinh va phan bo do dich (dy, dx)."""
    raw = raw_imgs.astype(np.float64)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), dpi=200)
    axes[0].imshow(raw.mean(axis=0), cmap="gray")
    axes[0].set_title(f"Mặt trung bình – gốc (Train)\n(độ lệch chuẩn pixel TB = {raw.std(axis=0).mean():.1f})", fontsize=10)
    axes[1].imshow(aligned_imgs.mean(axis=0), cmap="gray")
    axes[1].set_title(f"Mặt trung bình – sau căn chỉnh (Train)\n(độ lệch chuẩn pixel TB = {aligned_imgs.std(axis=0).mean():.1f})", fontsize=10)
    for ax in axes[:2]:
        ax.set_xticks([])
        ax.set_yticks([])
    bins = np.arange(-max_shift - 0.5, max_shift + 1.5, 1.0)
    axes[2].hist(shifts[:, 1], bins=bins, color="#4C72B0")
    axes[2].set_title("Độ dịch ngang dx (pixel)", fontsize=10)
    axes[3].hist(shifts[:, 0], bins=bins, color="#DD8452")
    axes[3].set_title("Độ dịch dọc dy (pixel)", fontsize=10)
    for ax in axes[2:]:
        ax.set_ylabel("Số ảnh")
        ax.grid(alpha=0.25, linestyle="--")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _pairwise_sq_dists(A, B):
    """Binh phuong khoang cach Euclidean ||a||^2 + ||b||^2 - 2ab, kich thuoc (len(A), len(B))."""
    d = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d, 0.0)


def _pixel_1nn_ablation(images, y, n_repeats=10):
    """Ablation 2x2 voi 1-NN tren pixel: (khong/co align) x (khong/co Histogram Equalization).

    Moi seed: reference cua FaceAligner chi fit tren phan train cua seed do de tranh data leakage.
    Chi dung de bien luan cho buoc tien xu ly, khong phai ket qua chinh cua do an.
    """
    gray_base = preprocess_images(images, size=config.IMG_SIZE, equalize=False, flatten=False, align=False) * 255.0
    X_raw = np.clip(gray_base / 255.0, 0.0, 1.0).reshape(len(images), -1)
    X_he = preprocess_images(images, size=config.IMG_SIZE, equalize=True, flatten=True, align=False)

    names = (
        "Goc (khong align, khong HE)",
        "Chi HE (khong align, co HE)",
        "Chi can chinh (co align, khong HE)",
        "Can chinh + HE",
    )
    accs = {n: [] for n in names}
    for seed in range(n_repeats):
        tr, te = split_indices(y, test_ratio=config.TEST_RATIO, seed=seed)
        aligned_stack = FaceAligner(
            n_iter=config.ALIGN_ITERS, max_shift=config.ALIGN_MAX_SHIFT
        ).fit(gray_base[tr]).transform(gray_base)
        X_align = np.clip(aligned_stack / 255.0, 0.0, 1.0).reshape(len(images), -1)
        X_both = preprocess_images(
            np.clip(np.round(aligned_stack), 0, 255).astype(np.uint8),
            equalize=True,
            flatten=True,
            align=False,
        )
        variants = {
            names[0]: X_raw,
            names[1]: X_he,
            names[2]: X_align,
            names[3]: X_both,
        }
        for name, X in variants.items():
            d = _pairwise_sq_dists(X[te], X[tr])
            accs[name].append(np.mean(y[tr][d.argmin(axis=1)] == y[te]))
    return {n: (float(np.mean(v)), float(np.std(v))) for n, v in accs.items()}


def main():
    raw_dir = Path(config.DATA_RAW_DIR)
    sample_dir = Path(config.DATA_SAMPLE_DIR)
    artifacts_dir = Path(config.ARTIFACTS_DIR)
    figures_dir = Path(config.FIGURES_DIR)

    # 1. Tai dataset va tao tap mau tai lap
    images, y = load_dataset(raw_dir, auto_download=True)
    create_sample_dataset(raw_dir, sample_dir, n_subjects=config.SAMPLE_N_SUBJECTS)

    # 2. Luu y chong data leakage: chia train/test TRUOC de FaceAligner chi fit tren train_idx
    train_idx, test_idx = split_indices(y, test_ratio=config.TEST_RATIO, seed=config.SEED)

    # 3. Tien xu ly: ban 2D (n, h, w) cho LBP va ban phang (n, d) cho PCA/LDA/Clustering
    images_preprocessed = preprocess_with_config(images, fit_idx=train_idx, flatten=False)
    X = images_preprocessed.reshape(images_preprocessed.shape[0], -1)
    saved_paths = save_processed_artifacts(
        X=X,
        images_preprocessed=images_preprocessed,
        y=y,
        train_idx=train_idx,
        test_idx=test_idx,
        artifacts_dir=artifacts_dir,
    )

    # 4. Kiem tra 5-fold Stratified CV tren tap train
    cv_splits = stratified_kfold_indices(y[train_idx], n_folds=config.N_FOLDS, seed=config.SEED)

    # 5. In thong ke EDA
    n_classes = len(np.unique(y))
    counts_per_class = np.bincount(y)
    raw_norm = images.astype(np.float64) / 255.0

    print("=== BAO CAO EDA & TIEN XU LY (TV1) ===")
    print(f"Dataset              : {config.DATASET.upper()} (AT&T / Olivetti Faces)")
    print(f"Tong so nguoi (lop)  : {n_classes}")
    print(f"Tong so anh          : {len(y)}")
    print(f"So anh / nguoi       : min={counts_per_class.min()}, max={counts_per_class.max()}")
    print(f"Kich thuoc anh goc   : {images.shape[1:]} (dtype={images.dtype})")
    print(f"Kich thuoc sau XL    : {images_preprocessed.shape[1:]} | X={X.shape} (dtype={X.dtype})")
    print(f"Dai gia tri X        : [{X.min():.4f}, {X.max():.4f}]")
    print(f"Mean/Std truoc XL    : {raw_norm.mean():.4f} +/- {raw_norm.std():.4f}")
    print(f"Mean/Std sau HistEq  : {X.mean():.4f} +/- {X.std():.4f}")
    print(
        f"Train / Test split   : {len(train_idx)} ({len(train_idx)/len(y):.0%}) / "
        f"{len(test_idx)} ({len(test_idx)/len(y):.0%})"
    )
    print(f"Stratified {config.N_FOLDS}-Fold CV : {[len(v) for _, v in cv_splits]} mau validation/fold")
    print("Artifacts da luu     :", ", ".join(str(p) for p in saved_paths.values()))

    # 5b. Khao sat tac dong cua can chinh khuon mat
    gray_resized = preprocess_images(
        images, size=config.IMG_SIZE, equalize=False, flatten=False, align=False
    ) * 255.0
    aligner = FaceAligner(n_iter=config.ALIGN_ITERS, max_shift=config.ALIGN_MAX_SHIFT).fit(gray_resized[train_idx])
    aligned_train, shifts_train = aligner.transform(gray_resized[train_idx], return_shifts=True)
    ablation = _pixel_1nn_ablation(images[train_idx], y[train_idx])
    print(
        f"Do dich can chinh (Train): |dy| TB={np.abs(shifts_train[:, 0]).mean():.2f}, "
        f"|dx| TB={np.abs(shifts_train[:, 1]).mean():.2f}, "
        f"max={np.abs(shifts_train).max()} px; "
        f"{np.mean(np.abs(shifts_train).sum(axis=1) > 0):.0%} anh bi dich"
    )
    for name, (m, sd) in ablation.items():
        print(f"1-NN pixel (Train) [{name:<35}]: {m:.4f} +/- {sd:.4f}")

    # 6. Ve va luu cac bieu do EDA
    fig_faces = figures_dir / "eda_sample_faces.png"
    fig_dist = figures_dir / "eda_class_distribution.png"
    _plot_sample_faces(images, images_preprocessed, y, fig_faces)
    _plot_class_distribution(y, train_idx, test_idx, fig_dist)
    fig_align = figures_dir / "eda_alignment.png"
    _plot_alignment(gray_resized[train_idx], aligned_train, shifts_train, config.ALIGN_MAX_SHIFT, fig_align)
    print(f"Da luu bieu do       : {fig_faces}, {fig_dist}, {fig_align}")


if __name__ == "__main__":
    main()
