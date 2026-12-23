"""Bước 2 – Tiền xử lý: tăng tương phản (Lec03), nhiễu và bộ lọc (Lec04), miền tần số (Lec05).

Người phụ trách: A (Thuan). Đọc PDF mục 6.

``preprocess`` là cấu hình chốt, được Bước 3–4 gọi lại. Các hàm còn lại phục vụ thí nghiệm so sánh
và hình minh hoạ cho báo cáo.
"""

import cv2
import numpy as np
import pandas as pd

from .config import BACKGROUND_THRESHOLD
from .data import cell_mask


# --------------------------------------------------------------------------- hàm phụ
def _stretch(gray, mask, r_lo, r_hi):
    """s = (r − r_lo) / (r_hi − r_lo) × 255, cắt về [0, 255]; nền = 0; trả uint8."""
    mask = mask.astype(bool)
    out = np.zeros(gray.shape, dtype=np.uint8)
    if r_hi <= r_lo:                     # ảnh phẳng (mọi pixel bằng nhau) -> không kéo giãn được
        out[mask] = gray[mask]
        return out
    s = (gray.astype(np.float32) - r_lo) / (r_hi - r_lo) * 255.0
    s = np.clip(s, 0, 255)
    # astype(uint8) cắt bỏ phần thập phân: 127,5 -> 127 (đúng ví dụ PDF 6.1)
    out[mask] = s[mask].astype(np.uint8)
    return out


# --------------------------------------------------------------------------- cấu hình chốt
def preprocess(bgr):
    """Tiền xử lý một ảnh tế bào.

    Returns:
        ``(denoised, gray, stretched, mask)``:
        - ``denoised``: ảnh màu đã lọc median 3x3;
        - ``gray``: ảnh xám của ``denoised``;
        - ``stretched``: ảnh xám đã kéo giãn theo phân vị 1–99% tính trên pixel tế bào, nền = 0,
          uint8;
        - ``mask``: mask tế bào 0/1 kiểu uint8.

    Raises:
        ValueError: ảnh không có pixel tế bào (toàn nền đen).
    """
    # 1. mask từ ảnh gốc
    mask = (bgr.max(axis=2) > BACKGROUND_THRESHOLD).astype(np.uint8)
    # 2. lọc median 3x3 rồi đổi sang xám
    denoised = cv2.medianBlur(bgr, 3)
    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    # 3. chỉ lấy pixel tế bào
    values = gray[mask.astype(bool)]
    if values.size == 0:
        raise ValueError("Ảnh không có pixel tế bào (toàn nền đen).")
    # 4. kéo giãn theo phân vị 1–99%
    r_lo, r_hi = np.percentile(values, (1, 99))
    stretched = _stretch(gray, mask, r_lo, r_hi)
    return denoised, gray, stretched, mask


# --------------------------------------------------------------------------- tăng tương phản
def min_max_stretch(gray, mask):
    """Kéo giãn min–max trên pixel tế bào (``mask`` kiểu bool); nền giữ đen. Trả về ảnh uint8."""
    values = gray[mask.astype(bool)]
    if values.size == 0:
        return np.zeros_like(gray, dtype=np.uint8)
    return _stretch(gray, mask, float(values.min()), float(values.max()))


def percentile_stretch(gray, mask, percentiles=(1, 99)):
    """Kéo giãn theo phân vị: s = (r − r_lo) / (r_hi − r_lo) × 255, cắt về [0, 255]; nền giữ đen.

    Ví dụ kiểm tra (PDF 6.1): r_lo = 7, r_hi = 73 thì pixel 40 thành 127.
    """
    values = gray[mask.astype(bool)]
    if values.size == 0:
        return np.zeros_like(gray, dtype=np.uint8)
    r_lo, r_hi = np.percentile(values, percentiles)
    return _stretch(gray, mask, r_lo, r_hi)


def equalize_in_mask(gray, mask):
    """Cân bằng histogram CHỈ trên pixel tế bào: s_k = (L − 1) · CDF(r_k); nền giữ đen."""
    mask = mask.astype(bool)
    out = np.zeros(gray.shape, dtype=np.uint8)
    values = gray[mask]
    if values.size == 0:
        return out
    hist = np.bincount(values.ravel(), minlength=256)[:256]   # n_k
    cdf = np.cumsum(hist) / values.size                       # CDF(r_k) = Σ_{j<=k} p(r_j)
    lut = np.round(255 * cdf).astype(np.uint8)                # bảng tra: s_k = (L−1)·CDF(r_k)
    out[mask] = lut[values]                                   # tra bảng cho pixel tế bào
    return out


def gamma_correction(gray, gamma=0.6, mask=None):
    """Biến đổi lũy thừa s = 255 · (r / 255)^gamma; gamma < 1 làm sáng vùng tối. Có mask thì nền giữ
    đen."""
    s = 255.0 * (gray.astype(np.float32) / 255.0) ** gamma
    out = np.round(np.clip(s, 0, 255)).astype(np.uint8)
    if mask is not None:
        out[~mask.astype(bool)] = 0
    return out


# --------------------------------------------------------------------------- nhiễu và bộ lọc
def add_salt_pepper_noise(img, amount=0.05, seed=0):
    """Thêm nhiễu muối tiêu: khoảng ``amount / 2`` số pixel thành 0 và ``amount / 2`` thành 255."""
    rng = np.random.default_rng(seed)
    r = rng.random(img.shape[:2])          # 1 số ngẫu nhiên [0,1) cho mỗi pixel
    noisy = img.copy()
    noisy[r < amount / 2] = 0                          # tiêu (đen)
    noisy[(r >= amount / 2) & (r < amount)] = 255      # muối (trắng)
    return noisy


def add_gaussian_noise(img, sigma=15, seed=0):
    """Thêm nhiễu Gaussian trung bình 0, độ lệch chuẩn ``sigma``; cắt về [0, 255], trả về uint8."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def psnr(reference, image, mask):
    """PSNR (dB) chỉ trong vùng tế bào: MSE = trung bình (f − f̂)², PSNR = 10 · log10(255² / MSE)."""
    mask = mask.astype(bool)
    diff = reference.astype(np.float64)[mask] - image.astype(np.float64)[mask]
    mse = np.mean(diff ** 2)
    if mse == 0:
        return float("inf")               # hai ảnh giống hệt nhau
    return float(10 * np.log10(255.0 ** 2 / mse))


def denoising_filters():
    """Trả về dict {tên bộ lọc: hàm nhận ảnh và trả ảnh} cho 3 bộ lọc 3x3 của Lec04:
    trung bình (``cv2.blur``), Gaussian (``cv2.GaussianBlur``), median (``cv2.medianBlur``)."""
    return {
        "Trung bình 3x3": lambda img: cv2.blur(img, (3, 3)),
        "Gaussian 3x3": lambda img: cv2.GaussianBlur(img, (3, 3), 0),
        "Median 3x3": lambda img: cv2.medianBlur(img, 3),
    }


def psnr_table(paths):
    """Bảng PSNR trung bình (dB) trên nhiều ảnh.

    Hàng = loại nhiễu ("Muối tiêu 5%", "Gaussian σ=15"); cột = "Ảnh nhiễu" và từng bộ lọc.
    Kỳ vọng: median tốt nhất với muối tiêu, lọc trung bình tốt hơn với Gaussian (PDF 6.3).
    """
    filters = denoising_filters()
    noise_makers = {
        "Muối tiêu 5%": lambda g, s: add_salt_pepper_noise(g, amount=0.05, seed=s),
        "Gaussian σ=15": lambda g, s: add_gaussian_noise(g, sigma=15, seed=s),
    }
    # scores[loại nhiễu][cột] = danh sách PSNR qua các ảnh
    scores = {noise: {col: [] for col in ["Ảnh nhiễu", *filters]} for noise in noise_makers}

    for i, path in enumerate(paths):
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mask = cell_mask(bgr)
        if not mask.any():
            continue
        for noise, make in noise_makers.items():
            noisy = make(gray, i)                      # seed khác nhau cho từng ảnh
            scores[noise]["Ảnh nhiễu"].append(psnr(gray, noisy, mask))
            for name, f in filters.items():
                scores[noise][name].append(psnr(gray, f(noisy), mask))

    table = {noise: {col: float(np.mean(v)) if v else np.nan for col, v in cols.items()}
             for noise, cols in scores.items()}
    return pd.DataFrame(table).T.round(2)


# --------------------------------------------------------------------------- miền tần số
def gaussian_frequency_filter(gray, cutoff=40, highpass=False):
    """Lọc Gaussian trong miền tần số (Lec05): H(u, v) = exp(−D² / 2D0²); thông cao dùng 1 − H."""
    M, N = gray.shape
    F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))   # dời tần số 0 về tâm

    u, v = np.ogrid[:M, :N]
    D2 = (u - M / 2) ** 2 + (v - N / 2) ** 2                    # D(u,v)² = khoảng cách tới tâm²
    H = np.exp(-D2 / (2.0 * cutoff ** 2))                       # Gaussian thông thấp
    if highpass:
        H = 1.0 - H

    g = np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))          # quay về miền không gian
    if highpass:
        g = np.abs(g)                                           # biên có thể âm -> lấy trị tuyệt đối
        g_max = g.max()
        g = g / g_max * 255.0 if g_max > 0 else g               # chuẩn hoá về [0, 255] để thấy rõ biên
    return np.clip(g, 0, 255).astype(np.uint8)


def fourier_spectrum(gray):
    """Phổ biên độ đã dời tâm, để hiển thị theo log(1 + |F|)."""
    F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))
    return np.log1p(np.abs(F))