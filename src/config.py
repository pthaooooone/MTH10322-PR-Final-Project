"""Các cấu hình thống nhất cho notebook và các module."""

SEED = 42
DATASET = "orl"       # Tập AT&T / ORL Olivetti Faces (40 người × 10 ảnh/người)
IMG_SIZE = (64, 64)   # (height, width) sau khi resize
N_FOLDS = 5           # số fold cho cross-validation

TEST_RATIO = 0.2
SAMPLE_N_SUBJECTS = 5
DATA_RAW_DIR = "data/raw"
DATA_SAMPLE_DIR = "data/sample"
ARTIFACTS_DIR = "artifacts"
FIGURES_DIR = "figures"

ALIGN_FACES = True        # căn chỉnh khuôn mặt (dịch tịnh tiến theo khuôn mặt trung bình)
ALIGN_ITERS = 3
ALIGN_MAX_SHIFT = 6       # pixel, trên ảnh 64x64
