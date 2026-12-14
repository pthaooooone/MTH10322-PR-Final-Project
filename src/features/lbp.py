from functools import lru_cache

import numpy as np

# 8 láng giềng (dy, dx), duyệt thuận chiều kim đồng hồ từ góc trên-trái; láng giềng thứ b ứng với bit b.
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def _rotl8(v, r):
    """Xoay vòng trái r bit của số 8 bit."""
    return ((v << r) | (v >> (8 - r))) & 0xFF


def _build_lut_raw(method):
    """Bảng ánh xạ mã LBP 8 bit (0..255) -> nhãn bin, và số bin tương ứng."""
    codes = range(256)
    if method == "basic":
        return np.arange(256), 256

    # Uniform: số lần chuyển 0<->1 trên vòng tròn <= 2
    uniform = [v for v in codes if bin(v ^ _rotl8(v, 1)).count("1") <= 2]

    if method == "uniform":  # LBP^{u2}: 58 mẫu uniform + 1 bin chung -> 59 bin
        lut = np.full(256, len(uniform))
        for i, v in enumerate(uniform):
            lut[v] = i
        return lut, len(uniform) + 1

    if method == "ri":  # bất biến xoay: lấy mã nhỏ nhất qua 8 phép xoay -> 36 bin
        canon = [min(_rotl8(v, r) for r in range(8)) for v in codes]
        ids = {c: i for i, c in enumerate(sorted(set(canon)))}
        return np.array([ids[c] for c in canon]), len(ids)

    if method == "riu2":  # bất biến xoay + uniform: uniform -> số bit 1 (0..8), còn lại -> 9 -> 10 bin
        lut = np.full(256, 9)
        for v in uniform:
            lut[v] = bin(v).count("1")
        return lut, 10

    raise ValueError(f"method phải thuộc {{'basic','uniform','ri','riu2'}}, nhận được {method!r}")


@lru_cache(maxsize=None)
def _build_lut(method):
    lut, n_bins = _build_lut_raw(method)
    lut.setflags(write=False)                          # bảng dùng chung qua cache: không cho sửa nhầm
    return lut, n_bins


def lbp_basic(img):
    """
    LBP cơ bản (P=8, R=1). Với mỗi pixel, so 8 láng giềng với pixel tâm:
    s(g_p - g_c) = 1 nếu g_p >= g_c, mã = sum_p s * 2^p.
    Trả về ma trận mã (H-2, W-2), kiểu uint8 (bỏ viền 1 pixel).
    """
    img = np.asarray(img)
    H, W = img.shape
    center = img[1:-1, 1:-1]
    code = np.zeros(center.shape, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(_OFFSETS):
        neighbor = img[1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]
        code |= (neighbor >= center).astype(np.uint8) << bit
    return code


def lbp_codes(img, method="uniform"):
    """Ảnh xám -> ma trận nhãn LBP theo biến thể `method`. Trả về (codes, n_bins)."""
    lut, n_bins = _build_lut(method)
    return lut[lbp_basic(img)], n_bins


def lbp_histogram(codes, n_bins, grid=(8, 8)):
    """
    Chia ma trận nhãn thành lưới grid=(gy, gx) ô, tính histogram chuẩn hoá L1 trong từng ô,
    rồi nối lại: vector đặc trưng có độ dài gy * gx * n_bins.
    """
    gy, gx = grid
    ys = np.linspace(0, codes.shape[0], gy + 1).astype(int)
    xs = np.linspace(0, codes.shape[1], gx + 1).astype(int)
    feats = []
    for i in range(gy):
        for j in range(gx):
            cell = codes[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].ravel()
            h = np.bincount(cell, minlength=n_bins).astype(np.float64)
            feats.append(h / max(h.sum(), 1.0))
    return np.concatenate(feats)


class LBPExtractor:
    """Trích đặc trưng LBP theo lưới ô cho tập ảnh. Giao diện: fit / transform như các bộ biến đổi khác."""

    def __init__(self, img_shape, method="uniform", grid=(8, 8)):
        self.img_shape = tuple(img_shape)
        self.method = method
        self.grid = tuple(grid)
        self.n_bins = _build_lut(method)[1]

    @property
    def n_features(self):
        return self.grid[0] * self.grid[1] * self.n_bins

    def fit(self, X=None, y=None):
        return self  # không có tham số học

    def transform(self, X):
        """X: (n, h*w) hoặc (n, h, w), giá trị float. Trả về (n, n_features)."""
        h, w = self.img_shape
        X = np.asarray(X).reshape(-1, h, w)
        return np.stack([
            lbp_histogram(*lbp_codes(img, self.method), grid=self.grid) for img in X
        ])

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
