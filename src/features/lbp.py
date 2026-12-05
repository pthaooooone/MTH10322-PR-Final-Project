"""Trích đặc trưng LBP (TV2)."""
import numpy as np


def lbp_image(img):
    """TODO (TV2): LBP cơ bản 3x3 trên một ảnh xám, trả về ảnh mã LBP."""
    raise NotImplementedError


def uniform_lbp_image(img):
    """TODO (TV2): Uniform LBP (59 nhãn)."""
    raise NotImplementedError


def lbp_histogram(img, grid=(8, 8), uniform=True):
    """TODO (TV2): chia ảnh theo lưới ô, ghép histogram từng ô thành một vector."""
    raise NotImplementedError


def extract_lbp_features(images, grid=(8, 8), uniform=True):
    """TODO (TV2): trả về ma trận đặc trưng (n, d)."""
    raise NotImplementedError
