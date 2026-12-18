"""Trich xuat dac trung Local Binary Patterns (LBP) theo luoi o (TV2)."""
from functools import lru_cache

import numpy as np

# 8 lang gieng (dy, dx) duyet thuan chieu kim dong ho tu goc tren-trai; lang gieng b ung voi bit b
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def _is_int(val):
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _rotl8(v, r):
    """Xoay vong trai r bit cua so nguyen 8 bit."""
    return ((v << r) | (v >> (8 - r))) & 0xFF


def _build_lut_raw(method):
    """Tao LUT anh xa ma LBP 8 bit (0..255) -> nhan bin va so bin tuong ung."""
    codes = range(256)
    if method == "basic":
        return np.arange(256), 256

    # Uniform LBP: so lan chuyen bit 0<->1 tren vong tron <= 2 (58 mau uniform + 1 bin chung)
    uniform = [v for v in codes if bin(v ^ _rotl8(v, 1)).count("1") <= 2]

    if method == "uniform":
        lut = np.full(256, len(uniform))
        for i, v in enumerate(uniform):
            lut[v] = i
        return lut, len(uniform) + 1

    if method == "ri":
        # Rotation-invariant (RI): lay ma nho nhat qua 8 phep xoay vong -> 36 bin
        canon = [min(_rotl8(v, r) for r in range(8)) for v in codes]
        ids = {c: i for i, c in enumerate(sorted(set(canon)))}
        return np.array([ids[c] for c in canon]), len(ids)

    if method == "riu2":
        # Rotation-invariant uniform (RIU2): uniform -> so bit 1 (0..8), con lai -> 9 (10 bin)
        lut = np.full(256, 9)
        for v in uniform:
            lut[v] = bin(v).count("1")
        return lut, 10

    raise ValueError(f"method phải thuộc {{'basic','uniform','ri','riu2'}}, nhận được {method!r}")


@lru_cache(maxsize=None)
def _build_lut(method):
    """Cache LUT dung chung va khoa ghi (read-only) de tranh bi sua nham."""
    lut, n_bins = _build_lut_raw(method)
    lut.setflags(write=False)
    return lut, n_bins


def lbp_basic(img):
    """LBP co ban (P=8, R=1): so sanh 8 lang gieng voi pixel tam (g_p >= g_c).

    Tra ve ma tran ma (H-2, W-2) kieu uint8 (bo vien 1 pixel).
    """
    img = np.asarray(img)
    if img.ndim != 2:
        raise ValueError(f"img phải là mảng 2D, nhận shape {img.shape}")
    H, W = img.shape
    if H < 3 or W < 3:
        raise ValueError(f"Kích thước ảnh phải >= (3, 3), nhận {img.shape}")
    center = img[1:-1, 1:-1]
    code = np.zeros(center.shape, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(_OFFSETS):
        neighbor = img[1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]
        code |= (neighbor >= center).astype(np.uint8) << bit
    return code


def lbp_codes(img, method="uniform"):
    """Chuyen anh xam 2D thanh ma tran nhan LBP theo bien the `method`. Tra ve (codes, n_bins)."""
    lut, n_bins = _build_lut(method)
    return lut[lbp_basic(img)], n_bins


def lbp_histogram(codes, n_bins, grid=(8, 8)):
    """Chia ma tran ma LBP thanh luoi grid=(gy, gx), tinh histogram chuan hoa L1 tung o roi noi lai."""
    codes = np.asarray(codes)
    if codes.ndim != 2:
        raise ValueError(f"codes phải là mảng 2D, nhận shape {codes.shape}")
    if len(grid) != 2 or not (_is_int(grid[0]) and _is_int(grid[1])):
        raise ValueError(f"grid phải là cặp 2 số nguyên dương, nhận {grid!r}")
    gy, gx = int(grid[0]), int(grid[1])
    if gy < 1 or gx < 1:
        raise ValueError(f"grid phải >= (1, 1), nhận {grid!r}")
    if gy > codes.shape[0] or gx > codes.shape[1]:
        raise ValueError(f"grid={grid} vượt quá kích thước ma trận mã {codes.shape}")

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
    """Trich dac trung LBP theo luoi o cho tap anh theo giao dien fit / transform."""

    def __init__(self, img_shape, method="uniform", grid=(8, 8)):
        if len(img_shape) != 2 or not (_is_int(img_shape[0]) and _is_int(img_shape[1])):
            raise ValueError(f"img_shape phải là cặp 2 số nguyên, nhận {img_shape!r}")
        h, w = int(img_shape[0]), int(img_shape[1])
        if h < 3 or w < 3:
            raise ValueError(f"img_shape phải >= (3, 3), nhận {img_shape!r}")
        if len(grid) != 2 or not (_is_int(grid[0]) and _is_int(grid[1])):
            raise ValueError(f"grid phải là cặp 2 số nguyên, nhận {grid!r}")
        gy, gx = int(grid[0]), int(grid[1])
        if gy < 1 or gx < 1 or gy > h - 2 or gx > w - 2:
            raise ValueError(f"grid={grid} không hợp lệ cho kích thước mã ({h - 2}, {w - 2})")

        self.img_shape = (h, w)
        self.method = method
        self.grid = (gy, gx)
        self.n_bins = _build_lut(method)[1]

    @property
    def n_features(self):
        return self.grid[0] * self.grid[1] * self.n_bins

    def fit(self, X=None, y=None):
        """Khong co tham so hoc; giu giao dien thong nhat voi cac bo bien doi khac."""
        return self

    def transform(self, X):
        """X: (n, h*w) hoac (n, h, w), gia tri float/uint8. Tra ve (n, n_features)."""
        h, w = self.img_shape
        X_arr = np.asarray(X)
        if X_arr.ndim == 2 and X_arr.shape[1] == h * w:
            X_imgs = X_arr.reshape(-1, h, w)
        elif X_arr.ndim == 3 and X_arr.shape[1:] == (h, w):
            X_imgs = X_arr
        else:
            raise ValueError(f"X phải có shape (n, {h * w}) hoặc (n, {h}, {w}), nhận {X_arr.shape}")
        if X_imgs.shape[0] == 0:
            return np.empty((0, self.n_features), dtype=np.float64)
        return np.stack([
            lbp_histogram(*lbp_codes(img, self.method), grid=self.grid) for img in X_imgs
        ])

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
