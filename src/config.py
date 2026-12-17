"""Cau hinh thong nhat cho notebook va cac module (TV1)."""

SEED = 42
DATASET = "orl"       # Tap AT&T / ORL Olivetti Faces (40 nguoi x 10 anh/nguoi)
IMG_SIZE = (64, 64)   # (height, width) sau khi resize
N_FOLDS = 5           # So fold cho Stratified K-Fold cross-validation

TEST_RATIO = 0.2
SAMPLE_N_SUBJECTS = 5
DATA_RAW_DIR = "data/raw"
DATA_SAMPLE_DIR = "data/sample"
ARTIFACTS_DIR = "artifacts"
FIGURES_DIR = "figures"

ALIGN_FACES = True        # Can chinh khuon mat (dich tinh tien theo khuon mat trung binh)
ALIGN_ITERS = 3
ALIGN_MAX_SHIFT = 6       # Pixel, tren anh 64x64
