"""Mọi hàm vẽ hình cho báo cáo. Mỗi hàm trả về ``matplotlib.figure.Figure``; notebook lưu bằng
``show(fig, "b3_morphology")`` vào ``reports/figures``.

Ai phụ trách bước nào viết hàm vẽ của bước đó. Phần dưới đây là của B (Bước 3, 4, Grad-CAM);
A và C thêm hàm của mình vào các mục tương ứng.
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .data import read_rgb


# =========================================================================== Bước 3 (B)
def plot_morphology(mask, se_size=15):
    """Hình 4 của PDF: mask gốc, erosion, dilation, opening, closing, opening − gốc.

    Args:
        mask: mask tế bào 0/1 (ví dụ ``data.cell_mask(bgr)``).
        se_size: kích thước phần tử cấu trúc elip (PDF dùng 15 x 15 để thấy rõ khác biệt).
    """
    m = (np.asarray(mask) > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (se_size, se_size))
    panels = {
        "Mask gốc A": m,
        "Erosion A ⊖ B": cv2.erode(m, k),
        "Dilation A ⊕ B": cv2.dilate(m, k),
        "Opening A ∘ B": cv2.morphologyEx(m, cv2.MORPH_OPEN, k),
        "Closing A • B": cv2.morphologyEx(m, cv2.MORPH_CLOSE, k),
        "Gradient (dilation − erosion)": cv2.morphologyEx(m, cv2.MORPH_GRADIENT, k),
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (title, img) in zip(axes.ravel(), panels.items()):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{title}\n{int(img.sum())} pixel")
        ax.axis("off")
    fig.suptitle(f"Phép hình thái học với phần tử cấu trúc elip {se_size} × {se_size}")
    fig.tight_layout()
    return fig


def plot_segmentation(paths, cell_se=None, dark_se=None, keep=None):
    """Hình 5 của PDF: mỗi dòng một ảnh — gốc, kéo giãn, mask tế bào, mask vùng đậm, viền
    (xanh = tế bào, đỏ = vùng đậm).

    Args:
        paths: danh sách đường dẫn ảnh (nên 4 ảnh, có ít nhất một ảnh dính mảnh tế bào khác).
        cell_se, dark_se: SE truyền cho ``segmentation.segment``; None = giá trị mặc định.
            So sánh trong báo cáo: ``cell_se=5`` (b3_segmentation_se5) với ``cell_se=15``
            (b3_segmentation_se15), giữ nguyên ``dark_se``.
        keep: cách chọn vùng tế bào (``"largest"`` / ``"thickest"``); None = mặc định.
    """
    from .segmentation import CELL_KEEP, CELL_SE_SIZE, DARK_SE_SIZE, segment

    cell_se = CELL_SE_SIZE if cell_se is None else cell_se
    dark_se = DARK_SE_SIZE if dark_se is None else dark_se
    keep = CELL_KEEP if keep is None else keep
    paths = list(paths)
    fig, axes = plt.subplots(len(paths), 5, figsize=(15, 3.2 * len(paths)), squeeze=False)
    titles = ["Gốc", "Kéo giãn 1–99%", "Mask tế bào", "Mask vùng đậm", "Viền"]
    for row, path in enumerate(paths):
        bgr = cv2.imread(str(path))
        cell, dark, det = segment(
            bgr, cell_se=cell_se, dark_se=dark_se, keep=keep, return_details=True
        )
        rgb = read_rgb(path)
        overlay = rgb.copy()
        for m, color in ((cell, (0, 255, 0)), (dark, (255, 0, 0))):
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(overlay, contours, -1, color, 2)
        imgs = [rgb, det["stretched"], cell, dark, overlay]
        for col, img in enumerate(imgs):
            ax = axes[row, col]
            ax.imshow(img, cmap=None if img.ndim == 3 else "gray")
            ax.axis("off")
            if row == 0:
                ax.set_title(titles[col])
        nc = dark.sum() / max(cell.sum(), 1)
        name = Path(str(path)).name
        axes[row, 0].set_title(f"{titles[0]}: {name}" if row == 0 else name, fontsize=9)
        axes[row, 3].set_title(
            f"{titles[3]}, nc_ratio = {nc:.2f}" if row == 0 else f"nc_ratio = {nc:.2f}",
            fontsize=9,
        )
    fig.suptitle(
        f"Phân đoạn: SE tế bào {cell_se} × {cell_se}, giữ vùng {keep}, "
        f"SE vùng đậm {dark_se} × {dark_se}, Otsu trên pixel tế bào"
    )
    fig.tight_layout()
    return fig


# =========================================================================== Bước 4 (B)
def plot_feature_boxplots(df, features, label_col="label"):
    """Boxplot từng đặc trưng theo lớp (hem / ALL); ``features`` nên là 5–8 đặc trưng đầu của
    ``features.rank_features``."""
    features = list(features)
    ncols = min(4, len(features))
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), squeeze=False)
    for ax, feat in zip(axes.ravel(), features):
        data = [df.loc[df[label_col] == lab, feat].dropna() for lab in (0, 1)]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks([1, 2], ["hem", "ALL"])
        ax.set_title(feat)
    for ax in axes.ravel()[len(features) :]:
        ax.axis("off")
    fig.suptitle("Phân bố đặc trưng theo lớp (không vẽ điểm ngoại lai)")
    fig.tight_layout()
    return fig


def plot_correlation(df, columns, threshold=0.95):
    """Ma trận tương quan Pearson giữa các đặc trưng; in đậm cặp |r| > ``threshold``
    (trùng thông tin, ví dụ diện tích và chu vi).

    Returns:
        ``(fig, high_pairs)``: ``high_pairs`` là danh sách (đặc trưng 1, đặc trưng 2, r).
    """
    columns = list(columns)
    corr = df[columns].corr()
    n = len(columns)
    fig, ax = plt.subplots(figsize=(0.45 * n + 3, 0.45 * n + 2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), columns, rotation=90, fontsize=7)
    ax.set_yticks(range(n), columns, fontsize=7)
    high_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            r = corr.iat[i, j]
            if abs(r) > threshold:
                high_pairs.append((columns[i], columns[j], float(r)))
                for a, b in ((i, j), (j, i)):
                    ax.text(
                        b, a, f"{r:.2f}", ha="center", va="center", fontsize=6, fontweight="bold"
                    )
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(f"Tương quan giữa các đặc trưng (số in: |r| > {threshold})")
    fig.tight_layout()
    return fig, high_pairs


# =========================================================================== Mở rộng (B)
def plot_grad_cam(images, cams, dark_masks=None, titles=None, alpha=0.45):
    """b7_grad_cam: mỗi dòng một ảnh — ảnh gốc, bản đồ nhiệt Grad-CAM, chồng nhiệt lên ảnh kèm
    viền vùng đậm của Bước 3 (màu trắng).

    Args:
        images: danh sách ảnh RGB uint8 (đã ``deep.dataset.denormalize`` hoặc resize 224 x 224).
        cams: danh sách bản đồ ``explain.grad_cam`` trong [0, 1], cùng kích thước ảnh.
        dark_masks: (tuỳ chọn) mask vùng đậm của ``segmentation.segment``; tự resize.
        titles: (tuỳ chọn) chú thích mỗi dòng, ví dụ "ALL thật, P(ALL)=0,93".
    """
    n = len(images)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    for i, (img, cam) in enumerate(zip(images, cams)):
        img = np.asarray(img)
        h, w = cam.shape
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        heat = plt.get_cmap("jet")(cam)[..., :3]
        blend = (1 - alpha) * img / 255.0 + alpha * heat
        axes[i, 0].imshow(img)
        axes[i, 1].imshow(cam, cmap="jet", vmin=0, vmax=1)
        axes[i, 2].imshow(np.clip(blend, 0, 1))
        if dark_masks is not None and dark_masks[i] is not None:
            m = cv2.resize(
                np.asarray(dark_masks[i], np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
            )
            axes[i, 2].contour(m, levels=[0.5], colors="white", linewidths=1)
        for ax in axes[i]:
            ax.axis("off")
        if titles is not None:
            axes[i, 0].set_title(titles[i], fontsize=9)
    axes[0, 1].set_title("Grad-CAM (layer4)")
    axes[0, 2].set_title("Chồng ảnh + viền vùng đậm")
    fig.tight_layout()
    return fig
