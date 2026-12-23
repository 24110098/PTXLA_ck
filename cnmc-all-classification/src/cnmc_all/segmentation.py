"""Bước 3 – Phân đoạn: ngưỡng Otsu, hình thái học, liên thông, lấp lỗ (Lec02, Lec07).

Người phụ trách: B. Đọc PDF chương 7.

``segment`` là cấu hình chốt, được Bước 4 gọi lại. ``erode_manual`` / ``dilate_manual`` cài đặt
đúng định nghĩa của Lec07 để chứng minh hiểu thuật toán; ``check_manual_morphology`` so với OpenCV.
"""

import cv2
import numpy as np

from .preprocessing import preprocess

# Hai phần tử cấu trúc tách riêng (có thể chuyển sang config.py sau khi báo A):
# - CELL_SE_SIZE: opening mask tế bào. Phải lớn hơn "cổ" nối mảnh tế bào khác dính vào
#   (ảnh UID_H18_11_5: SE 5 và 11 không cắt được, SE 15 cắt được).
# - DARK_SE_SIZE: closing / opening vùng đậm. Phải nhỏ: SE 11 lấp kín gần hết tế bào,
#   nc_ratio lên 0,90–0,97 và không còn phân biệt được hai lớp.
CELL_SE_SIZE = 15
DARK_SE_SIZE = 5
# Cách chọn vùng tế bào sau opening (xem ``select_component``). Giữ "largest" cho tới khi bảng
# ``features.compare_cell_se`` trên toàn bộ dữ liệu cho thấy "thickest" tốt hơn.
CELL_KEEP = "largest"
KEEP_RULES = ("largest", "thickest")

# ma trận A của PDF mục 7.2: khối 4 x 4 và một pixel lồi ra ở hàng 4 (mảnh vụn)
EXAMPLE_MASK = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=np.uint8,
)


# --------------------------------------------------------------------------- hàm phụ
def ellipse_se(size):
    """Phần tử cấu trúc elip ``size x size`` (tế bào tròn nên B tròn giữ viền trơn)."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def largest_component(mask):
    """Giữ vùng liên thông 8 lớn nhất (Lec02). Trả mask 0/1 uint8; mask rỗng thì trả nguyên."""
    mask = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:  # chỉ có nền
        return mask
    # stats[0] là nền nên bỏ đi, chỉ số vùng thật phải cộng 1
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == biggest).astype(np.uint8)


def thickest_component(mask):
    """Giữ vùng liên thông 8 "dày" nhất: vùng chứa điểm xa nền nhất (biến đổi khoảng cách).

    Giá trị biến đổi khoảng cách tại một pixel là khoảng cách từ pixel đó tới pixel nền gần nhất,
    nên điểm lớn nhất là tâm của hình tròn lớn nhất nằm lọt trong mask. Tế bào thật là một khối
    tròn đặc; mảnh tế bào khác dính vào thường mỏng, nhiều thùy. Vì vậy khi mảnh dính có DIỆN TÍCH
    lớn hơn tế bào (ảnh UID_H19_31_5_hem trên Kaggle), "largest" giữ nhầm mảnh còn "thickest"
    vẫn giữ đúng tế bào. Chỉ có một vùng thì hai cách cho cùng kết quả.
    """
    mask = (mask > 0).astype(np.uint8)
    n, labels = cv2.connectedComponents(mask, connectivity=8)
    if n <= 2:  # chỉ có nền, hoặc đúng một vùng
        return mask
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return (labels == labels[y, x]).astype(np.uint8)


def select_component(mask, keep=CELL_KEEP):
    """Giữ một vùng liên thông: ``keep="largest"`` (diện tích lớn nhất) hoặc ``"thickest"``."""
    if keep == "largest":
        return largest_component(mask)
    if keep == "thickest":
        return thickest_component(mask)
    raise ValueError(f"keep phải là một trong {KEEP_RULES}, nhận {keep!r}")


# --------------------------------------------------------------------------- lấp lỗ
def fill_holes(mask):
    """Lấp lỗ bên trong đối tượng (Lec07).

    Loang (floodFill) từ góc (0, 0): mọi pixel nền nối được với góc là nền thật; pixel 0 còn lại
    nằm kẹt bên trong đối tượng, tức là lỗ. Kết quả tương đương thuật toán lấp lỗ lặp
    X_k = (X_{k-1} ⊕ B) ∩ A^c của Lec07 nhưng nhanh hơn.

    Args:
        mask: ảnh nhị phân (0 / khác 0). Giả định góc (0, 0) là nền.

    Returns:
        Mask 0/1 kiểu uint8 đã lấp lỗ.
    """
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape
    flood = m.copy() * 255
    # floodFill cần mask phụ lớn hơn ảnh 2 pixel mỗi chiều
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    holes = flood == 0  # pixel không loang tới được = lỗ
    return (m.astype(bool) | holes).astype(np.uint8)


# --------------------------------------------------------------------------- phân đoạn chốt
def segment(bgr, cell_se=CELL_SE_SIZE, dark_se=DARK_SE_SIZE, keep=CELL_KEEP, return_details=False):
    """Phân đoạn một ảnh tế bào thành mask tế bào và mask vùng đậm (PDF 7.3).

    Các bước:
        1. ``preprocess``: lọc median, ảnh xám kéo giãn 1–99% (``st``) và mask tế bào thô.
        2. Opening mask tế bào bằng SE elip ``cell_se``: xoá đốm, mảnh nhỏ hơn SE, cắt "cổ" hẹp
           nối với mảnh tế bào khác.
        3. Liên thông 8, giữ một vùng (bỏ mảnh tế bào khác vừa bị cắt rời): vùng lớn nhất
           (``keep="largest"``) hoặc vùng dày nhất (``keep="thickest"``, xem
           ``thickest_component``).
        4. Lấp lỗ.
        5. Otsu CHỈ trên ``st[cell > 0]`` (đưa cả ảnh thì 89% số 0 của nền làm Otsu chỉ tìm ranh
           giới nền / tế bào). Pixel tối hơn ngưỡng là vùng đậm (chất nhiễm sắc đậm).
        6. Closing rồi opening vùng đậm bằng SE ``dark_se`` cho liền, bỏ lốm đốm.

    Hai SE tách riêng vì hai việc cần kích thước ngược nhau: mask tế bào cần SE lớn để cắt mảnh
    dính vào, vùng đậm cần SE nhỏ để không bị lấp kín (xem ghi chú ở ``CELL_SE_SIZE``).

    Lưu ý cho báo cáo: tế bào lympho gần như toàn nhân, nên mask thứ hai là "vùng đậm",
    không phải "nhân".

    Args:
        bgr: ảnh màu BGR uint8 (``cv2.imread``).
        cell_se: kích thước SE elip cho mask tế bào (thử 5, 11, 15).
        dark_se: kích thước SE elip cho vùng đậm.
        keep: cách chọn vùng tế bào, ``"largest"`` hoặc ``"thickest"``.
        return_details: True thì trả thêm dict ``stretched``, ``gray``, ``denoised``,
            ``otsu_threshold`` để vẽ hình và trích đặc trưng mà không phải tiền xử lý lại.

    Returns:
        ``(cell, dark)``: hai mask 0/1 uint8; hoặc ``(cell, dark, details)``.

    Raises:
        ValueError: ảnh toàn nền đen (từ ``preprocess``).
    """
    denoised, gray, stretched, mask = preprocess(bgr)

    cell = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse_se(cell_se))
    cell = select_component(cell, keep)
    cell = fill_holes(cell)

    values = stretched[cell > 0]
    if values.size == 0:  # opening xoá hết (tế bào quá nhỏ): dùng mask thô
        cell = fill_holes(select_component(mask, keep))
        values = stretched[cell > 0]

    # cv2.threshold cần mảng 2 chiều, nên đưa dãy pixel tế bào về dạng cột
    t, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = ellipse_se(dark_se)
    dark = ((stretched <= t) & (cell > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, k)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, k)
    dark &= cell  # closing có thể lấn ra ngoài tế bào

    if not return_details:
        return cell, dark
    details = {
        "denoised": denoised,
        "gray": gray,
        "stretched": stretched,
        "otsu_threshold": float(t),
    }
    return cell, dark, details


# --------------------------------------------------------------------------- hình thái học tự viết
def _as_se(se):
    se = np.asarray(se, dtype=bool)
    if se.ndim != 2 or se.shape[0] % 2 == 0 or se.shape[1] % 2 == 0:
        raise ValueError("Phần tử cấu trúc phải là mảng 2 chiều, kích thước lẻ.")
    return se


def erode_manual(mask, se):
    """Co (erosion) theo định nghĩa: ô = 1 chỉ khi MỌI ô dưới B (chỗ B = 1) đều là 1.

    Ngoài biên ảnh coi là 1, giống mặc định của ``cv2.erode``, để kết quả trùng OpenCV.
    """
    a = mask > 0
    se = _as_se(se)
    ph, pw = se.shape[0] // 2, se.shape[1] // 2
    padded = np.pad(a, ((ph, ph), (pw, pw)), constant_values=True)
    h, w = a.shape
    out = np.ones_like(a)
    for dy, dx in zip(*np.nonzero(se)):  # dịch ảnh theo từng ô của B rồi lấy AND
        out &= padded[dy : dy + h, dx : dx + w]
    return out.astype(np.uint8)


def dilate_manual(mask, se):
    """Giãn (dilation) theo định nghĩa Lec07: A ⊕ B = {z | (B̂)_z ∩ A ≠ ∅}, B̂ là B lật qua tâm.

    Ngoài biên ảnh coi là 0. Lưu ý: ``cv2.dilate`` KHÔNG lật B. Với B đối xứng (vuông, elip)
    lật hay không như nhau nên kết quả trùng OpenCV; với B lệch thì
    ``dilate_manual(A, B) == cv2.dilate(A, B[::-1, ::-1])``.
    """
    a = mask > 0
    se = _as_se(se)[::-1, ::-1]  # phản xạ B theo định nghĩa A ⊕ B
    ph, pw = se.shape[0] // 2, se.shape[1] // 2
    padded = np.pad(a, ((ph, ph), (pw, pw)), constant_values=False)
    h, w = a.shape
    out = np.zeros_like(a)
    for dy, dx in zip(*np.nonzero(se)):  # dịch ảnh theo từng ô của B rồi lấy OR
        out |= padded[dy : dy + h, dx : dx + w]
    return out.astype(np.uint8)


def check_manual_morphology(mask=None, se=None):
    """So erosion / dilation / opening / closing tự viết với OpenCV.

    Chỉ trùng hoàn toàn khi ``se`` đối xứng qua tâm (mặc định vuông 3 x 3, hoặc elip), vì
    ``cv2.dilate`` không lật B như định nghĩa sách (xem ``dilate_manual``).

    Args:
        mask: mask 0/1; mặc định là ma trận A của PDF 7.2.
        se: phần tử cấu trúc; mặc định hình vuông 3 x 3 toàn số 1.

    Returns:
        dict ``{tên phép: (kết quả tự viết, kết quả OpenCV, trùng nhau?)}`` và khoá ``"all_equal"``.
    """
    a = EXAMPLE_MASK if mask is None else (np.asarray(mask) > 0).astype(np.uint8)
    se = np.ones((3, 3), np.uint8) if se is None else np.asarray(se, np.uint8)

    manual = {
        "erosion": erode_manual(a, se),
        "dilation": dilate_manual(a, se),
        "opening": dilate_manual(erode_manual(a, se), se),
        "closing": erode_manual(dilate_manual(a, se), se),
    }
    opencv = {
        "erosion": cv2.erode(a, se),
        "dilation": cv2.dilate(a, se),
        "opening": cv2.morphologyEx(a, cv2.MORPH_OPEN, se),
        "closing": cv2.morphologyEx(a, cv2.MORPH_CLOSE, se),
    }
    result = {
        name: (manual[name], opencv[name], bool(np.array_equal(manual[name], opencv[name])))
        for name in manual
    }
    result["all_equal"] = all(v[2] for v in result.values())
    return result
