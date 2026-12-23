"""Bước 1 – Khám phá dữ liệu: thống kê ảnh và histogram chuẩn hoá (Lec02, Lec03)."""

import cv2
import numpy as np
import pandas as pd

from .config import RANDOM_SEED
from .data import cell_mask


def _read_bgr(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    return bgr


def image_info(path):
    """shape, dtype, background_ratio, cell_pixels, gray_min/max/mean/std (chỉ trên pixel tế bào).
    Ảnh UID_H13_10_1_hem.jpg: tỉ lệ nền ~0,894, trung bình xám ~46 (PDF 2.6)."""
    bgr = _read_bgr(path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = cell_mask(bgr)
    cell = gray[mask]
    has_cell = cell.size > 0
    return {
        "shape": bgr.shape,
        "dtype": str(bgr.dtype),
        "background_ratio": float(1 - mask.mean()),
        "cell_pixels": int(mask.sum()),
        "gray_min": int(cell.min()) if has_cell else None,
        "gray_max": int(cell.max()) if has_cell else None,
        "gray_mean": float(cell.mean()) if has_cell else None,
        "gray_std": float(cell.std()) if has_cell else None,
    }


def normalized_histogram(gray, mask):
    """p(r_k) = n_k / MN ; m = Σ r_k p(r_k) ; σ² = Σ (r_k − m)² p(r_k). Trả (p, mean, variance)."""
    mask = mask.astype(bool)
    values = gray[mask]
    n_k = np.bincount(values.ravel(), minlength=256)[:256]
    MN = n_k.sum()
    if MN == 0:
        raise ValueError("Mask không có pixel tế bào nào.")
    p = n_k / MN
    r_k = np.arange(256)
    mean = float(np.sum(r_k * p))
    variance = float(np.sum((r_k - mean) ** 2 * p))
    return p, mean, variance


def per_image_stats(df, n=300, seed=RANDOM_SEED):
    """Bảng cell_type, area, gray_mean, gray_std cho tối đa n ảnh mỗi lớp (để vẽ boxplot)."""
    sample = (df.groupby("cell_type", group_keys=False)
                .sample(frac=1, random_state=seed)
                .groupby("cell_type").head(n))
    rows = []
    for path, cell_type in zip(sample["path"], sample["cell_type"]):
        bgr = _read_bgr(path)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mask = cell_mask(bgr)
        cell = gray[mask]
        if cell.size == 0:
            continue
        rows.append({"cell_type": cell_type, "area": int(mask.sum()),
                     "gray_mean": float(cell.mean()), "gray_std": float(cell.std())})
    return pd.DataFrame(rows, columns=["cell_type", "area", "gray_mean", "gray_std"])