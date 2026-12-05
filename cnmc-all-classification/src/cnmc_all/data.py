"""Bước 1 – Đọc dữ liệu: liệt kê ảnh, mã người, đọc ảnh, mask tế bào."""

import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import BACKGROUND_THRESHOLD, CLASS_LABELS, FOLDS, IMAGE_EXTENSIONS, RANDOM_SEED

# "UID_" + (chữ H tuỳ có) + chữ số + "_"  ; H13 = người khoẻ số 13, 11 = bệnh nhân số 11
_PATIENT_PATTERN = re.compile(r"UID_(H?\d+)_")


def patient_id(filename):
    """'UID_H13_10_1_hem.jpg' -> 'H13'; 'UID_11_10_1_all.bmp' -> '11'; sai mẫu -> None."""
    name = Path(str(filename)).name
    match = _PATIENT_PATTERN.search(name)
    return match.group(1) if match else None


def list_images(train_dir, limit=None, seed=RANDOM_SEED):
    """Bảng mọi ảnh: cột path, fold, cell_type, label, patient_id.
    limit = số ảnh tối đa mỗi (fold, lớp) để chạy thử nhanh; None = lấy hết."""
    train_dir = Path(train_dir)
    rng = np.random.default_rng(seed)
    rows = []
    for fold in FOLDS:
        for cell_type, label in CLASS_LABELS.items():
            folder = train_dir / fold / cell_type
            files = sorted(p for p in folder.glob("*")
                           if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if limit is not None and len(files) > limit:
                idx = rng.choice(len(files), size=limit, replace=False)
                files = [files[i] for i in sorted(idx)]
            for path in files:
                rows.append({"path": str(path), "fold": fold, "cell_type": cell_type,
                             "label": label, "patient_id": patient_id(path)})
    return pd.DataFrame(rows, columns=["path", "fold", "cell_type", "label", "patient_id"])


def count_table(df):
    """Số ảnh và số người theo fold x lớp (có dòng/cột total). Đủ dữ liệu: tổng 10.661 ảnh."""
    images = df.pivot_table(index="fold", columns="cell_type", values="path",
                            aggfunc="count", margins=True, margins_name="total", fill_value=0)
    images.columns = [f"images_{c}" for c in images.columns]
    patients = df.groupby(["fold", "cell_type"])["patient_id"].nunique().unstack(fill_value=0)
    patients.columns = [f"patients_{c}" for c in patients.columns]
    return images.join(patients)


def read_rgb(path):
    """Đọc ảnh, đổi BGR (OpenCV) sang RGB để vẽ bằng matplotlib."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def cell_mask(bgr, threshold=BACKGROUND_THRESHOLD):
    """True ở pixel tế bào (kênh màu lớn nhất > threshold), False ở nền đen."""
    return bgr.max(axis=2) > threshold