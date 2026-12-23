"""Test Bước 3 – phân đoạn (B)."""

import cv2
import numpy as np

from cnmc_all import segmentation as seg


def _synthetic_cell(radius=80, inner=40, debris=True):
    """Tế bào giả: đĩa nhạt bán kính ``radius``, vùng đậm bán kính ``inner``, một đốm vụn."""
    img = np.zeros((450, 450, 3), np.uint8)
    cv2.circle(img, (225, 225), radius, (150, 90, 130), -1)
    cv2.circle(img, (225, 225), inner, (80, 40, 70), -1)
    if debris:
        img[50:53, 50:53] = 200
    return img


def test_manual_morphology_matches_pdf_example():
    res = seg.check_manual_morphology()
    assert res["all_equal"]
    erosion = res["erosion"][0]
    assert erosion.sum() == 4 and erosion[2:4, 2:4].all()  # lõi 2 x 2
    opening = res["opening"][0]
    assert opening.sum() == 16 and opening[3, 5] == 0  # pixel lồi ra biến mất


def test_manual_morphology_matches_opencv_random_ellipse_se():
    rng = np.random.default_rng(0)
    mask = (rng.random((60, 70)) > 0.4).astype(np.uint8)
    assert seg.check_manual_morphology(mask, seg.ellipse_se(7))["all_equal"]


def test_fill_holes():
    m = np.zeros((50, 50), np.uint8)
    cv2.circle(m, (25, 25), 15, 1, -1)
    original = m.copy()
    m[20:23, 20:23] = 0
    filled = seg.fill_holes(m)
    assert filled.dtype == np.uint8 and set(np.unique(filled)) <= {0, 1}
    assert np.array_equal(filled, original)


def test_largest_component_keeps_biggest():
    m = np.zeros((40, 40), np.uint8)
    m[5:10, 5:10] = 1
    m[20:35, 20:35] = 1
    out = seg.largest_component(m)
    assert out.sum() == 15 * 15 and out[7, 7] == 0


def test_segment_synthetic_cell():
    cell, dark = seg.segment(_synthetic_cell())
    assert cell.dtype == np.uint8 and dark.dtype == np.uint8
    assert abs(cell.sum() - np.pi * 80**2) / (np.pi * 80**2) < 0.02
    assert abs(dark.sum() - np.pi * 40**2) / (np.pi * 40**2) < 0.05
    assert cell[51, 51] == 0  # đốm vụn bị loại
    assert not (dark & (1 - cell)).any()  # vùng đậm nằm trong tế bào


def test_segment_details_and_empty_image():
    _, _, det = seg.segment(_synthetic_cell(), return_details=True)
    assert {"stretched", "gray", "denoised", "otsu_threshold"} <= set(det)
    try:
        seg.segment(np.zeros((20, 20, 3), np.uint8))
    except ValueError:
        pass
    else:
        raise AssertionError("ảnh toàn nền phải báo ValueError")


def _cell_with_attached_fragment():
    """Tế bào chính bán kính 80 + mảnh tế bào khác bán kính 25, nối bằng một "cổ" rộng 8 pixel
    (giống ảnh thật UID_H18_11_5_hem.jpg)."""
    img = _synthetic_cell(debris=False)
    cv2.circle(img, (225, 75), 25, (150, 90, 130), -1)  # mảnh tế bào khác
    img[95:150, 221:229] = (150, 90, 130)  # cổ nối, rộng 8 pixel
    return img


def test_cell_se_removes_attached_fragment():
    img = _cell_with_attached_fragment()
    area = np.pi * 80**2
    small, _ = seg.segment(img, cell_se=5)  # SE nhỏ hơn cổ: mảnh vẫn dính
    assert small[75, 225] == 1 and small.sum() > 1.08 * area  # + mảnh + cổ
    cell, _ = seg.segment(img)  # mặc định CELL_SE_SIZE = 15 > cổ: mảnh bị cắt rời rồi bỏ
    assert cell[75, 225] == 0 and abs(cell.sum() - area) / area < 0.02


def test_dark_se_independent_of_cell_se():
    """SE tế bào lớn không được làm vùng đậm phình ra (nc_ratio vẫn ≈ 0,25)."""
    cell, dark = seg.segment(_synthetic_cell(), cell_se=15, dark_se=5)
    assert abs(dark.sum() / cell.sum() - 0.25) < 0.03


def test_dilate_manual_reflects_asymmetric_se():
    """Sách lật B khi giãn, OpenCV thì không: với B lệch, kết quả bằng cv2.dilate của B lật."""
    rng = np.random.default_rng(1)
    mask = (rng.random((30, 30)) > 0.5).astype(np.uint8)
    se = np.array([[0, 1, 0], [0, 1, 1], [0, 0, 0]], np.uint8)
    assert np.array_equal(seg.erode_manual(mask, se), cv2.erode(mask, se))
    assert np.array_equal(seg.dilate_manual(mask, se), cv2.dilate(mask, se[::-1, ::-1].copy()))
    assert not np.array_equal(seg.dilate_manual(mask, se), cv2.dilate(mask, se))


def _cell_with_large_thin_fragment():
    """Tế bào tròn bán kính 50 + mảnh dính dài, mỏng (28 x 330 pixel) có diện tích LỚN HƠN tế bào,
    nối bằng cổ rộng 8 pixel (giống ảnh UID_H19_31_5_hem trên Kaggle)."""
    img = np.zeros((450, 450, 3), np.uint8)
    cv2.circle(img, (225, 110), 50, (150, 90, 130), -1)
    cv2.circle(img, (225, 110), 25, (80, 40, 70), -1)
    img[200:228, 60:390] = (150, 90, 130)  # mảnh dính: 9.240 pixel > π·50² ≈ 7.854
    img[158:202, 221:229] = (150, 90, 130)  # cổ nối
    return img


def test_thickest_keeps_round_cell_when_fragment_is_larger():
    img = _cell_with_large_thin_fragment()
    wrong, _ = seg.segment(img, cell_se=15, keep="largest")
    assert wrong[214, 100] == 1 and wrong[110, 225] == 0  # giữ nhầm mảnh dính
    cell, dark = seg.segment(img, cell_se=15, keep="thickest")
    assert cell[110, 225] == 1 and cell[214, 100] == 0
    assert abs(cell.sum() - np.pi * 50**2) / (np.pi * 50**2) < 0.03
    assert abs(dark.sum() / cell.sum() - 0.25) < 0.04


def test_thickest_equals_largest_for_single_cell():
    img = _synthetic_cell()
    a, _ = seg.segment(img, keep="largest")
    b, _ = seg.segment(img, keep="thickest")
    assert np.array_equal(a, b)


def test_select_component_rejects_unknown_rule():
    import pytest

    with pytest.raises(ValueError):
        seg.select_component(np.ones((5, 5), np.uint8), keep="center")
