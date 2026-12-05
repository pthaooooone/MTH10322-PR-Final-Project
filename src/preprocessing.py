"""Tiền xử lý ảnh khuôn mặt (TV1)."""

import numpy as np
from PIL import Image


def to_grayscale(image):
    """Chuyển ảnh 2D hoặc 3D (RGB/RGBA) sang ảnh xám float64 theo chuẩn BT.601."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[..., 0]
    raise ValueError(f"Ảnh đầu vào có shape không hợp lệ: {arr.shape}")


def resize_image(image, size):
    """Resize ảnh xám 2D về kích thước (height, width) bằng nội suy song tuyến tính (PIL)."""
    target_h, target_w = int(size[0]), int(size[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Kích thước resize không hợp lệ: {size}")

    arr = np.asarray(image, dtype=np.float32)
    pil_img = Image.fromarray(arr, mode="F")
    # Lưu ý: PIL.Image.resize nhận (width, height), ngược thứ tự với (height, width) của numpy
    resized = pil_img.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float64)


def _to_uint8_scale(image_2d):
    """Đưa ảnh xám 2D về thang rời rạc [0, 255] kiểu uint8.

    Quy ước theo dtype: ảnh nguyên (uint8...) giữ nguyên thang 0..255; ảnh thực (float)
    có max <= 1 được hiểu là thang [0, 1] và nhân 255.
    """
    raw = np.asarray(image_2d)
    if raw.size == 0:
        raise ValueError("Ảnh đầu vào rỗng.")
    arr = raw.astype(np.float64)
    if raw.dtype.kind == "f" and arr.min() >= 0.0 and arr.max() <= 1.0:
        arr = arr * 255.0
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def _equalize_uint8(img_u8, n_bins=256):
    """Cân bằng sáng cho ảnh uint8: s = round((CDF(r) - CDF_min) / (N - CDF_min) * (L - 1))."""
    if n_bins < 2:
        raise ValueError("n_bins phải >= 2.")
    if n_bins == 256:
        idx = img_u8.astype(np.int64, copy=False)
    else:
        idx = np.clip(
            np.round(img_u8.astype(np.float64) * (n_bins - 1) / 255.0).astype(np.int64),
            0,
            n_bins - 1,
        )

    hist = np.bincount(idx.ravel(), minlength=n_bins)
    cdf = np.cumsum(hist)

    nonzero = cdf[cdf > 0]
    cdf_min = int(nonzero[0]) if nonzero.size > 0 else 0
    total = int(idx.size)

    if total == cdf_min:  # ảnh hằng số: không có gì để cân bằng
        return idx.astype(np.float64) / float(n_bins - 1)

    lut = np.round((cdf - cdf_min) / (total - cdf_min) * (n_bins - 1)).astype(np.int64)
    lut = np.clip(lut, 0, n_bins - 1)
    return lut[idx].astype(np.float64) / float(n_bins - 1)


def histogram_equalization(image, n_bins=256):
    """Tự cài đặt cân bằng sáng Histogram Equalization bằng numpy.

    Trả về ảnh 2D kiểu float64 chuẩn hóa trong [0.0, 1.0].
    """
    return _equalize_uint8(_to_uint8_scale(image), n_bins=n_bins)


def _translate(image, dy, dx):
    """Dịch nội dung ảnh xuống dy hàng, sang phải dx cột; vùng trống lấp bằng pixel biên."""
    h, w = image.shape
    p = max(abs(int(dy)), abs(int(dx)))
    if p == 0:
        return image.copy()
    padded = np.pad(image, p, mode="edge")
    return padded[p - dy:p - dy + h, p - dx:p - dx + w]


def _prepare_normalized_fft(images, H_fft, W_fft):
    """Chuẩn hóa zero-mean unit-L2 và tính liên hợp phức rfft2 cho tập ảnh (n, h, w)."""
    _, h, w = images.shape
    means = images.mean(axis=(1, 2), keepdims=True)
    a = images - means
    norms = np.linalg.norm(a, axis=(1, 2))
    valid = norms >= 1e-12
    safe_norms = np.where(valid, norms, 1.0)[:, None, None]
    a = np.where(valid[:, None, None], a / safe_norms, 0.0)

    a_pad = np.zeros((images.shape[0], H_fft, W_fft), dtype=np.float64)
    a_pad[:, :h, :w] = a
    a_conj = np.conj(np.fft.rfft2(a_pad, axes=(-2, -1)))
    return a_conj, valid


def _batch_best_shifts(images, reference, max_shift, a_conj_fft=None, valid_mask=None):
    """Tìm mảng (n, 2) các độ dịch nguyên (dy, dx) cực đại hóa tương quan chéo tuyến tính."""
    max_shift = int(max_shift)
    if max_shift < 0:
        raise ValueError("max_shift phải >= 0.")
    n, h, w = images.shape
    shifts = np.zeros((n, 2), dtype=np.int64)
    if n == 0 or max_shift == 0:
        return shifts

    eff_dy = min(max_shift, h - 1)
    eff_dx = min(max_shift, w - 1)
    if eff_dy == 0 and eff_dx == 0:
        return shifts

    b = reference - reference.mean()
    norm_b = float(np.linalg.norm(b))
    if norm_b < 1e-12:
        return shifts
    b = b / norm_b

    H_fft = h + 2 * eff_dy
    W_fft = w + 2 * eff_dx
    if a_conj_fft is None or valid_mask is None:
        a_conj_fft, valid_mask = _prepare_normalized_fft(images, H_fft, W_fft)

    b_pad = np.zeros((H_fft, W_fft), dtype=np.float64)
    b_pad[:h, :w] = b
    b_fft = np.fft.rfft2(b_pad)
    corr = np.fft.irfft2(b_fft[None, :, :] * a_conj_fft, s=(H_fft, W_fft), axes=(-2, -1))

    dy_vals = np.arange(-eff_dy, eff_dy + 1)
    dx_vals = np.arange(-eff_dx, eff_dx + 1)
    sub = corr[:, (dy_vals % H_fft)[:, None], (dx_vals % W_fft)[None, :]]

    dist2_grid = (dy_vals[:, None] ** 2 + dx_vals[None, :] ** 2)
    max_vals = sub.max(axis=(1, 2), keepdims=True)
    tied = sub >= (max_vals - 1e-12)
    masked_dist = np.where(tied, dist2_grid[None, :, :], 10**18)
    flat_idx = masked_dist.reshape(n, -1).argmin(axis=1)
    iy, ix = np.unravel_index(flat_idx, dist2_grid.shape)

    shifts[valid_mask, 0] = dy_vals[iy[valid_mask]]
    shifts[valid_mask, 1] = dx_vals[ix[valid_mask]]
    return shifts


def _best_shift(image, reference, max_shift):
    """Tìm (dy, dx) nguyên, |dy|,|dx| <= max_shift, cực đại hóa tương quan chéo tuyến tính.

    Sử dụng zero-padded FFT 2D trên ảnh đã khử trung bình và chuẩn hóa L2 để tránh
    hiệu ứng quấn vòng (wrap-around/aliasing) và xử lý an toàn ảnh hằng số.
    """
    shifts = _batch_best_shifts(image[None, ...], reference, max_shift)
    return int(shifts[0, 0]), int(shifts[0, 1])


class FaceAligner:
    """Căn chỉnh khuôn mặt bằng phép dịch nguyên (tự cài, chỉ dùng numpy), theo kiểu fit/transform.

    fit(images): ước lượng khuôn mặt tham chiếu (reference_) CHỈ từ các ảnh được đưa vào.
        Lặp n_iter lần: (1) lấy khuôn mặt trung bình hiện tại, (2) với mỗi ảnh gốc tìm phép dịch
        nguyên làm cực đại tương quan chéo tuyến tính với khuôn mặt trung bình, (3) khử trôi tâm
        bằng cách trừ độ dịch trung bình của vòng lặp rồi dịch từ ảnh gốc để sai số không cộng dồn.
        reference_ là trung bình của tập đã căn chỉnh.
    transform(images): dịch từng ảnh về khớp reference_. Ảnh test không tham gia ước lượng
        reference_, nên không có rò rỉ thông tin từ test sang bước tiền xử lý.

    Chỉ bù lệch tịnh tiến, không bù xoay hay đổi tỉ lệ. images: (n, h, w) thang 0..255.
    """

    def __init__(self, n_iter=3, max_shift=6):
        if n_iter < 0:
            raise ValueError("n_iter phải >= 0.")
        if max_shift < 0:
            raise ValueError("max_shift phải >= 0.")
        self.n_iter = int(n_iter)
        self.max_shift = int(max_shift)
        self.reference_ = None

    def fit(self, images):
        imgs = np.asarray(images, dtype=np.float64)
        if imgs.ndim != 3 or imgs.shape[0] == 0:
            raise ValueError("images phải có shape (n, h, w) với n > 0.")
        _, h, w = imgs.shape
        eff_dy = min(self.max_shift, h - 1)
        eff_dx = min(self.max_shift, w - 1)
        a_conj, valid_mask = (
            _prepare_normalized_fft(imgs, h + 2 * eff_dy, w + 2 * eff_dx)
            if self.n_iter > 0 and self.max_shift > 0 and (eff_dy > 0 or eff_dx > 0)
            else (None, None)
        )
        aligned = imgs.copy()
        for _ in range(self.n_iter):
            reference = aligned.mean(axis=0)
            iter_shifts = _batch_best_shifts(
                imgs, reference, self.max_shift, a_conj_fft=a_conj, valid_mask=valid_mask
            )
            # Khử template drift: giữ tâm trung bình của reference không bị trôi qua các vòng
            mean_shift = np.round(iter_shifts.mean(axis=0)).astype(np.int64)
            iter_shifts = np.clip(iter_shifts - mean_shift, -self.max_shift, self.max_shift)
            for i in range(imgs.shape[0]):
                aligned[i] = _translate(imgs[i], int(iter_shifts[i, 0]), int(iter_shifts[i, 1]))
        self.reference_ = aligned.mean(axis=0)
        return self

    def transform(self, images, return_shifts=False):
        if self.reference_ is None:
            raise RuntimeError("Cần gọi fit() trước transform().")
        imgs = np.asarray(images, dtype=np.float64)
        if imgs.ndim != 3 or imgs.shape[1:] != self.reference_.shape:
            raise ValueError("images phải có shape (n, h, w) cùng kích thước với ảnh đã fit.")
        shifts = _batch_best_shifts(imgs, self.reference_, self.max_shift)
        out = np.empty_like(imgs)
        for i in range(imgs.shape[0]):
            out[i] = _translate(imgs[i], int(shifts[i, 0]), int(shifts[i, 1]))
        return (out, shifts) if return_shifts else out

    def fit_transform(self, images, return_shifts=False):
        return self.fit(images).transform(images, return_shifts=return_shifts)


def align_faces(images, n_iter=3, max_shift=6, return_shifts=False):
    """Căn chỉnh cả tập ảnh với tham chiếu ước lượng từ chính tập đó (fit_transform).

    Chú ý: nếu tập gồm cả ảnh test thì reference chứa thông tin của test. Khi chia train/test,
    dùng FaceAligner().fit(ảnh_train) rồi transform(tất_cả).
    """
    return FaceAligner(n_iter=n_iter, max_shift=max_shift).fit_transform(images, return_shifts=return_shifts)


def preprocess_images(images, size=None, equalize=True, flatten=True, align=False,
                      align_iters=3, align_max_shift=6, align_fit_idx=None):
    """Tiền xử lý tập ảnh khuôn mặt: chuyển xám -> resize -> căn chỉnh -> cân bằng sáng -> [0, 1].

    Parameters
    ----------
    images : array-like hoặc danh sách ảnh (n, h, w) hoặc (n, h, w, c).
    size : tuple[int, int] | None
        Kích thước đầu ra (height, width). Nếu None giữ nguyên kích thước gốc.
    equalize : bool, default=True
        Có áp dụng Histogram Equalization để cân bằng sáng hay không.
    flatten : bool, default=True
        Nếu True trả về (n, h*w); nếu False trả về (n, h, w) để trích LBP theo lưới ô.
    align : bool, default=False
        Căn chỉnh khuôn mặt bằng FaceAligner (cần cả tập ảnh cùng kích thước). Mặc định False;
        để dùng đúng cấu hình của nhóm hãy gọi preprocess_with_config().
    align_fit_idx : array-like | None
        Chỉ số các ảnh dùng để ước lượng khuôn mặt tham chiếu (truyền train_idx để tránh rò rỉ từ
        tập test). None = dùng toàn bộ ảnh (có rò rỉ nhẹ nếu sau đó mới chia train/test).

    Returns
    -------
    np.ndarray
        Mảng float64 trong đoạn [0.0, 1.0].
    """
    if len(images) == 0:
        raise ValueError("Tập ảnh đầu vào rỗng.")

    gray_list = []
    for img in images:
        raw = np.asarray(img)
        gray = to_grayscale(raw)
        # Quy ước theo dtype: ảnh float có max <= 1 là thang [0, 1]; ảnh nguyên là thang 0..255
        if raw.dtype.kind == "f" and gray.min() >= 0.0 and gray.max() <= 1.0:
            gray = gray * 255.0
        if size is not None and gray.shape != (int(size[0]), int(size[1])):
            gray = resize_image(gray, size)
        gray_list.append(gray)

    stack = np.stack(gray_list, axis=0)
    if align:
        fit_stack = stack if align_fit_idx is None else stack[np.asarray(align_fit_idx)]
        aligner = FaceAligner(n_iter=align_iters, max_shift=align_max_shift).fit(fit_stack)
        stack = aligner.transform(stack)

    processed = []
    for gray in stack:
        if equalize:
            processed.append(_equalize_uint8(np.clip(np.round(gray), 0, 255).astype(np.uint8)))
        else:
            processed.append(np.clip(gray / 255.0, 0.0, 1.0))

    out = np.stack(processed, axis=0).astype(np.float64)
    if flatten:
        return out.reshape(out.shape[0], -1)
    return out


def preprocess_with_config(images, fit_idx=None, flatten=True):
    """Tiền xử lý theo đúng cấu hình chung của nhóm trong src/config.py (nguồn duy nhất).

    fit_idx: chỉ số tập train dùng để ước lượng khuôn mặt tham chiếu khi căn chỉnh.
    TV2/TV3 nếu cần tiền xử lý lại từ ảnh thô hãy gọi hàm này thay vì preprocess_images trực tiếp.
    """
    from src import config

    return preprocess_images(
        images,
        size=config.IMG_SIZE,
        equalize=True,
        flatten=flatten,
        align=config.ALIGN_FACES,
        align_iters=config.ALIGN_ITERS,
        align_max_shift=config.ALIGN_MAX_SHIFT,
        align_fit_idx=fit_idx,
    )
