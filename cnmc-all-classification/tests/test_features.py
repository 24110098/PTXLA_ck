"""Test Bước 4 – đặc trưng (B). Số kỳ vọng lấy từ PDF mục 8.1."""

import cv2
import numpy as np
import pandas as pd
import pytest
from skimage.feature import graycomatrix, graycoprops

from cnmc_all import features as ft


def _cell_image(seed=0, inner=40):
    rng = np.random.default_rng(seed)
    img = np.zeros((450, 450, 3), np.uint8)
    cv2.circle(img, (225, 225), 80, (150, 90, 130), -1)
    cv2.circle(img, (225, 225), inner, (80, 40, 70), -1)
    noise = rng.normal(0, 5, img.shape) * (img > 0)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def test_square_circularity_is_pi_over_4():
    m = np.zeros((400, 400), np.uint8)
    m[100:300, 100:300] = 1
    f = ft.shape_features(m)
    assert f["circularity"] == pytest.approx(np.pi / 4, abs=0.002)
    assert f["solidity"] == pytest.approx(1.0)


def test_circle_circularity_below_one():
    m = np.zeros((400, 400), np.uint8)
    cv2.circle(m, (200, 200), 100, 1, -1)
    assert ft.shape_features(m)["circularity"] == pytest.approx(0.893, abs=0.01)


def test_ellipse_eccentricity():
    m = np.zeros((400, 400), np.uint8)
    cv2.ellipse(m, (200, 200), (100, 60), 0, 0, 360, 1, -1)
    assert ft.shape_features(m)["eccentricity"] == pytest.approx(0.8, abs=0.01)


def test_empty_mask_gives_nan():
    f = ft.shape_features(np.zeros((10, 10), np.uint8))
    assert all(np.isnan(v) for v in f.values())


def test_glcm_hand_example_matches_pdf():
    img = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [0, 2, 2, 2], [2, 2, 3, 3]], np.uint8)
    p = graycomatrix(img, [1], [0], levels=4)
    assert p[:, :, 0, 0].tolist() == [[2, 2, 1, 0], [0, 2, 0, 0], [0, 0, 3, 1], [0, 0, 0, 1]]
    assert graycoprops(p, "contrast")[0, 0] == pytest.approx(7 / 12)
    assert graycoprops(p, "homogeneity")[0, 0] == pytest.approx(9.7 / 12)


def test_extract_features_has_27_named_values():
    f = ft.extract_features(_cell_image())
    assert list(f) == ft.feature_names() and len(f) == 27
    assert f["nc_ratio"] == pytest.approx(0.25, abs=0.03)
    assert all(np.isfinite(v) for v in f.values())


def test_batch_extraction_with_cache_and_errors(tmp_path):
    paths = []
    for i, inner in enumerate((30, 40, 50)):
        p = tmp_path / f"UID_H{i}_1_1_hem.jpg"
        cv2.imwrite(str(p), _cell_image(i, inner))
        paths.append(str(p))
    paths.append(str(tmp_path / "missing.jpg"))  # ảnh lỗi
    df = pd.DataFrame({"path": paths, "label": [0, 1, 0, 1], "fold": "fold_0"})
    cache = tmp_path / "features.csv"
    out = ft.extract_features_batch(df, cache_path=cache, verbose=False)
    assert len(out) == 4 and cache.exists()
    assert out["error"].iloc[3] != "" and out["area"].isna().iloc[3]
    assert ft.feature_columns(out) == ft.feature_names()
    again = ft.extract_features_batch(df.iloc[:3], cache_path=cache, verbose=False)
    pd.testing.assert_frame_equal(again[ft.feature_names()], out.iloc[:3][ft.feature_names()])

    filled, med = ft.fill_missing(out, columns=ft.feature_names())
    assert not filled[ft.feature_names()].isna().any().any()
    assert filled["area"].iloc[3] == med["area"]


def test_rank_features_separation():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "label": [1] * 50 + [0] * 50,
            "perfect": np.r_[np.arange(50) + 100, np.arange(50)],
            "noise": rng.normal(size=100),
        }
    )
    table = ft.rank_features(df, columns=["perfect", "noise"])
    assert table["feature"].iloc[0] == "perfect"
    assert table["separation"].iloc[0] == pytest.approx(1.0)
    assert table["direction"].iloc[0] == "ALL > hem"
    assert table["separation"].iloc[1] < 0.3


def test_cache_keeps_other_images_and_separates_se(tmp_path):
    paths = []
    for i, inner in enumerate((30, 40, 50, 60)):
        p = tmp_path / f"UID_H{i}_1_1_hem.jpg"
        cv2.imwrite(str(p), _cell_image(i, inner))
        paths.append(str(p))
    cache = tmp_path / "features.csv"
    train = pd.DataFrame({"path": paths[:3], "label": 0})
    test = pd.DataFrame({"path": paths[3:], "label": 0})

    ft.extract_features_batch(train, cache_path=cache, verbose=False)
    ft.extract_features_batch(test, cache_path=cache, verbose=False)
    assert len(pd.read_csv(cache)) == 4  # gọi cho tập test không xoá dòng của train

    ft.extract_features_batch(test, cache_path=cache, cell_se=5, verbose=False)
    store = pd.read_csv(cache)
    assert len(store) == 5 and set(store["cell_se"]) == {5, 15}  # SE khác là dòng khác

    out = ft.extract_features_batch(test, cache_path=cache, cell_se=5, verbose=False)
    expected = ft.extract_features(paths[3], cell_se=5)
    assert out["area"].iloc[0] == pytest.approx(expected["area"])
    assert "cell_se" not in ft.feature_columns(out)


def test_error_rows_are_not_cached(tmp_path):
    cache = tmp_path / "features.csv"
    ok = tmp_path / "UID_H1_1_1_hem.jpg"
    cv2.imwrite(str(ok), _cell_image())
    df = pd.DataFrame({"path": [str(ok), str(tmp_path / "missing.jpg")], "label": [0, 1]})
    out = ft.extract_features_batch(df, cache_path=cache, verbose=False)
    assert out["error"].iloc[1] != ""
    assert pd.read_csv(cache)["path"].tolist() == [str(ok)]  # ảnh lỗi để lần sau thử lại


def _cell_with_fragment(seed=0):
    """Tế bào bán kính 80 + mảnh tế bào khác bán kính 25 nối bằng cổ rộng 8 pixel."""
    img = _cell_image(seed)
    cv2.circle(img, (225, 75), 25, (150, 90, 130), -1)
    img[95:150, 221:229] = (150, 90, 130)
    return img


def test_compare_cell_se_table(tmp_path):
    rows = []
    for i in range(2):
        for cell_type, label, img in (
            ("hem", 0, _cell_image(i)),
            ("all", 1, _cell_with_fragment(i)),
        ):
            p = tmp_path / f"UID_{i}_1_1_{cell_type}.jpg"
            cv2.imwrite(str(p), img)
            rows.append({"path": str(p), "cell_type": cell_type, "label": label})
    df = pd.DataFrame(rows)
    cache = tmp_path / "features.csv"

    table = ft.compare_cell_se(df, cache_path=cache, cell_se_values=(5, 15), verbose=False)
    assert len(table) == 4 and set(table["số ảnh"]) == {2}
    assert len(pd.read_csv(cache)) == 8  # 4 ảnh x 2 SE, một file cache dùng chung

    t = table.set_index(["cell_se", "lớp"])
    low = "% ảnh độ tròn < 0,6"
    assert t.loc[(5, "all"), low] == 100 and t.loc[(15, "all"), low] == 0  # SE 15 bỏ mảnh dính
    assert t.loc[(15, "all"), "độ tròn TB"] > t.loc[(5, "all"), "độ tròn TB"] + 0.3
    assert t.loc[(15, "hem"), "độ tròn trung vị"] == pytest.approx(
        t.loc[(5, "hem"), "độ tròn trung vị"], abs=0.01
    )  # ảnh bình thường gần như không đổi
    assert t.loc[(15, "hem"), "nc_ratio TB"] == pytest.approx(0.25, abs=0.03)


def test_cache_from_v4_without_keep_column_is_reused(tmp_path):
    p = tmp_path / "UID_H1_1_1_hem.jpg"
    cv2.imwrite(str(p), _cell_image())
    df = pd.DataFrame({"path": [str(p)], "label": [0]})
    cache = tmp_path / "features.csv"
    ft.extract_features_batch(df, cache_path=cache, verbose=False)
    old = pd.read_csv(cache).drop(columns="keep")  # giả lập cache của v4
    old["area"] = -1.0  # đánh dấu để biết lần sau có lấy từ cache không
    old.to_csv(cache, index=False)
    out = ft.extract_features_batch(df, cache_path=cache, keep="largest", verbose=False)
    assert out["area"].iloc[0] == -1.0  # dòng v4 được coi là keep="largest"
    out = ft.extract_features_batch(df, cache_path=cache, keep="thickest", verbose=False)
    assert out["area"].iloc[0] > 0  # keep khác: trích lại
    assert set(pd.read_csv(cache)["keep"]) == {"largest", "thickest"}


def test_compare_cell_se_with_keep_values(tmp_path):
    p = tmp_path / "UID_H1_1_1_hem.jpg"
    cv2.imwrite(str(p), _cell_image())
    df = pd.DataFrame({"path": [str(p)], "cell_type": ["hem"], "label": [0]})
    table = ft.compare_cell_se(
        df, cell_se_values=(15, 21), keep_values=("largest", "thickest"), verbose=False
    )
    assert table[["keep", "cell_se"]].values.tolist() == [
        ["largest", 15],
        ["largest", 21],
        ["thickest", 15],
        ["thickest", 21],
    ]


def test_select_top_features_drops_redundant():
    rank = pd.DataFrame({"feature": ["area", "contrast_d1", "contrast_d2", "b_mean", "r_mean"]})
    pairs = [("contrast_d1", "contrast_d2", 0.985), ("r_mean", "b_mean", 0.96)]
    assert ft.select_top_features(rank, pairs, n=3) == ["area", "contrast_d1", "b_mean"]
    assert ft.select_top_features(rank, n=2) == ["area", "contrast_d1"]
    # chuỗi a–b, b–c: b bị bỏ vì trùng a, c vẫn được giữ vì không trùng đặc trưng nào đã nhận
    chain = pd.DataFrame({"feature": ["a", "b", "c"]})
    assert ft.select_top_features(chain, [("a", "b", 0.99), ("b", "c", 0.99)]) == ["a", "c"]


def test_auc_robustness():
    rng = np.random.default_rng(0)
    n = 400
    label = np.repeat([0, 1], n // 2)
    df = pd.DataFrame(
        {
            "label": label,
            "area": rng.normal(25_000 + 10_000 * label, 5_000),
            "circularity": rng.uniform(0.7, 0.9, n),
        }
    )
    df.loc[:19, "circularity"] = 0.4  # 20 ảnh "phân đoạn lỗi"
    out = ft.auc_robustness(df, columns=["area", "circularity"])
    assert set(out.columns) >= {"feature", "auc_all", "auc_clean", "delta", "n_removed"}
    assert out["n_removed"].iloc[0] == 20
    row = out.set_index("feature").loc["area"]
    assert row["auc_all"] > 0.85 and abs(row["delta"]) < 0.03
