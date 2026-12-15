"""Bước 4 – Trích đặc trưng: hình dạng, màu, biên, tần số, kết cấu (Lec02–Lec05, Lec07).

Người phụ trách: B. Đọc PDF chương 8.

Mỗi tế bào được mô tả bằng 27 số:

- Hình dạng (7): area, perimeter, circularity, solidity, eccentricity, extent, nc_ratio
- Màu (9): mean / std / skew của kênh B, G, R, chỉ trên pixel tế bào
- Biên (2): sobel_mean, lap_var
- Tần số (1): fft_high_ratio
- Kết cấu GLCM (8): contrast, homogeneity, energy, correlation ở khoảng cách 1 và 2,
  trung bình 4 hướng
"""

import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from skimage.feature import graycomatrix, graycoprops

from .segmentation import CELL_KEEP, CELL_SE_SIZE, DARK_SE_SIZE, segment

# cột thông tin, không phải đặc trưng
META_COLUMNS = [
    "path",
    "fold",
    "cell_type",
    "label",
    "patient_id",
    "error",
    "cell_se",
    "dark_se",
    "keep",
]
# khoá của file cache: cùng một ảnh trích với SE khác nhau là hai dòng khác nhau
CACHE_KEYS = ["path", "cell_se", "dark_se", "keep"]

SHAPE_NAMES = ["area", "perimeter", "circularity", "solidity", "eccentricity", "extent"]
GLCM_PROPS = ["contrast", "homogeneity", "energy", "correlation"]
GLCM_LEVELS = 32
GLCM_DISTANCES = (1, 2)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
FFT_RADIUS = 30


# --------------------------------------------------------------------------- hình dạng
def shape_features(mask):
    """Đặc trưng hình dạng của viền ngoài lớn nhất trong ``mask`` (PDF 8, ví dụ 8.1).

    - area A = ``contourArea``; perimeter P = ``arcLength`` (Lec02)
    - circularity = 4πA / P²: hình vuông ra π/4 ≈ 0,785; hình tròn trên lưới pixel chỉ ≈ 0,89
      vì chu vi bậc thang dài hơn chu vi thật
    - solidity = A / diện tích bao lồi (Lec07)
    - eccentricity = √(1 − (b/a)²) của elip khớp (``fitEllipse``, cần ≥ 5 điểm viền)
    - extent = A / diện tích hình chữ nhật bao

    Returns:
        dict 6 khoá; mask rỗng hoặc quá nhỏ thì giá trị là NaN (``fill_missing`` xử lý sau).
    """
    out = dict.fromkeys(SHAPE_NAMES, np.nan)
    m = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return out
    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    perimeter = float(cv2.arcLength(c, True))
    out["area"] = area
    out["perimeter"] = perimeter
    if perimeter > 0:
        out["circularity"] = 4 * np.pi * area / perimeter**2
    hull_area = float(cv2.contourArea(cv2.convexHull(c)))
    if hull_area > 0:
        out["solidity"] = area / hull_area
    _, _, w, h = cv2.boundingRect(c)
    if w * h > 0:
        out["extent"] = area / (w * h)
    if len(c) >= 5:
        (_, _), (d1, d2), _ = cv2.fitEllipse(c)
        a, b = max(d1, d2) / 2, min(d1, d2) / 2  # bán trục lớn, bán trục nhỏ
        if a > 0:
            out["eccentricity"] = float(np.sqrt(max(0.0, 1 - (b / a) ** 2)))
    return out


# --------------------------------------------------------------------------- màu
def color_features(bgr, cell):
    """Trung bình, độ lệch chuẩn, skewness = (1/N)Σ((r − m)/σ)³ của từng kênh B, G, R (Lec03)."""
    out = {}
    m = cell > 0
    for i, ch in enumerate("bgr"):
        v = bgr[..., i][m].astype(np.float64)
        mean = v.mean() if v.size else np.nan
        std = v.std() if v.size else np.nan
        skew = np.mean(((v - mean) / std) ** 3) if v.size and std > 0 else np.nan
        out[f"{ch}_mean"], out[f"{ch}_std"], out[f"{ch}_skew"] = mean, std, skew
    return out


# --------------------------------------------------------------------------- biên, tần số
def edge_features(gray, cell):
    """sobel_mean = trung bình √(Gx² + Gy²); lap_var = phương sai Laplacian (Lec04).

    Chỉ tính trên phần trong của tế bào (mask co 2 pixel), để bước nhảy tế bào / nền đen không
    lấn át biên bên trong.
    """
    inner = cv2.erode((cell > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if not inner.any():
        inner = cell > 0
    g = gray.astype(np.float64)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    lap = cv2.Laplacian(g, cv2.CV_64F, ksize=1)  # nhân 3x3 [0 1 0; 1 -4 1; 0 1 0]
    return {
        "sobel_mean": float(np.sqrt(gx**2 + gy**2)[inner].mean()),
        "lap_var": float(lap[inner].var()),
    }


def fft_high_ratio(gray, cell, radius=FFT_RADIUS):
    """Tỉ lệ năng lượng phổ |F|² nằm ngoài bán kính ``radius`` quanh tâm / tổng năng lượng (Lec05).

    Trừ trung bình trong tế bào trước khi biến đổi để thành phần DC và nền không chiếm hết năng
    lượng; tế bào lốm đốm, nhiều chi tiết thì tỉ lệ này lớn.
    """
    m = cell > 0
    g = np.zeros(gray.shape, np.float64)
    g[m] = gray[m] - gray[m].mean()
    power = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2
    rows, cols = gray.shape
    u, v = np.ogrid[:rows, :cols]
    d2 = (u - rows / 2) ** 2 + (v - cols / 2) ** 2
    total = power.sum()
    return float(power[d2 > radius**2].sum() / total) if total > 0 else np.nan


# --------------------------------------------------------------------------- kết cấu
def glcm_features(gray, cell, levels=GLCM_LEVELS, distances=GLCM_DISTANCES, angles=GLCM_ANGLES):
    """GLCM chỉ trên pixel tế bào: lượng tử về ``levels`` mức, đếm cặp ở các khoảng cách / hướng.

    Nền được gán mức riêng (0) rồi bỏ hàng / cột 0 khỏi ma trận đếm, nên cặp có dính nền không
    được tính. Kết quả mỗi thuộc tính là trung bình 4 hướng, tách theo khoảng cách
    (ví dụ ``glcm_contrast_d1``).
    """
    m = cell > 0
    q = np.zeros(gray.shape, np.uint8)
    q[m] = 1 + (gray[m].astype(np.int32) * levels // 256)  # mức 1..levels
    counts = graycomatrix(
        q,
        distances=list(distances),
        angles=list(angles),
        levels=levels + 1,
        symmetric=True,
        normed=False,
    )
    counts = counts[1:, 1:].astype(np.float64)  # bỏ các cặp có nền
    sums = counts.sum(axis=(0, 1), keepdims=True)
    p = np.divide(counts, sums, out=np.zeros_like(counts), where=sums > 0)
    out = {}
    for prop in GLCM_PROPS:
        values = graycoprops(p, prop)  # shape (khoảng cách, hướng)
        for i, d in enumerate(distances):
            out[f"glcm_{prop}_d{d}"] = float(np.nanmean(values[i]))
    return out


# --------------------------------------------------------------------------- một ảnh
def extract_features(image, cell_se=CELL_SE_SIZE, dark_se=DARK_SE_SIZE, keep=CELL_KEEP):
    """Trích 27 đặc trưng của một ảnh tế bào.

    Args:
        image: đường dẫn ảnh hoặc ảnh BGR uint8.
        cell_se, dark_se: kích thước hai phần tử cấu trúc cho ``segment``.
        keep: cách chọn vùng tế bào cho ``segment`` (``"largest"`` / ``"thickest"``).

    Returns:
        dict ``{tên đặc trưng: giá trị}`` (thứ tự cố định, xem ``feature_names``).
    """
    if isinstance(image, (str, Path)):
        bgr = cv2.imread(str(image))
        if bgr is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {image}")
    else:
        bgr = image
    cell, dark, det = segment(bgr, cell_se=cell_se, dark_se=dark_se, keep=keep, return_details=True)

    feats = shape_features(cell)
    cell_area = float(cell.sum())
    feats["nc_ratio"] = float(dark.sum()) / cell_area if cell_area > 0 else np.nan
    feats.update(color_features(det["denoised"], cell))
    feats.update(edge_features(det["gray"], cell))
    feats["fft_high_ratio"] = fft_high_ratio(det["stretched"], cell)
    feats.update(glcm_features(det["stretched"], cell))
    return feats


def feature_names():
    """Danh sách 27 tên đặc trưng theo đúng thứ tự của ``extract_features``."""
    names = SHAPE_NAMES + ["nc_ratio"]
    names += [f"{ch}_{s}" for ch in "bgr" for s in ("mean", "std", "skew")]
    names += ["sobel_mean", "lap_var", "fft_high_ratio"]
    names += [f"glcm_{p}_d{d}" for p in GLCM_PROPS for d in GLCM_DISTANCES]
    return names


# --------------------------------------------------------------------------- cả bảng
def _read_cache(cache_path, columns):
    """Đọc TOÀN BỘ file cache (mọi ảnh, mọi SE). Không có file thì trả bảng rỗng."""
    if cache_path is None or not Path(cache_path).exists():
        return pd.DataFrame(columns=columns)
    store = pd.read_csv(cache_path)
    for key in ("cell_se", "dark_se"):
        if key not in store.columns:  # cache kiểu cũ chưa ghi SE: giữ lại nhưng không dùng
            warnings.warn(
                f"Cache {cache_path} chưa có cột {key} (bản cũ): các dòng cũ sẽ bị bỏ qua.",
                stacklevel=3,
            )
            store[key] = np.nan
    if "keep" not in store.columns:  # bản v2–v4 chưa có tham số keep, khi đó luôn là "largest"
        store["keep"] = "largest"
    store["error"] = store["error"].astype(object).fillna("") if "error" in store.columns else ""
    return store


def extract_features_batch(
    df, cache_path=None, cell_se=CELL_SE_SIZE, dark_se=DARK_SE_SIZE, keep=CELL_KEEP, verbose=True
):
    """Trích đặc trưng cho mọi ảnh trong ``df`` (bảng của ``data.list_images``), có cache.

    - Ảnh lỗi (không đọc được, toàn nền, ...) vẫn giữ một dòng: đặc trưng NaN, cột ``error``
      ghi lý do; ``fill_missing`` điền sau. Nhờ vậy số ảnh luôn bằng ``len(df)``.
    - ``cache_path`` (CSV): khoá là (``path``, ``cell_se``, ``dark_se``, ``keep``). Chỉ trích những
      ảnh chưa có trong cache với đúng bộ tham số này; cache của v4 (chưa có cột ``keep``) vẫn dùng
      được, coi như ``keep="largest"``. Khi ghi, mọi dòng cũ được GIỮ NGUYÊN (ảnh của tập
      khác, SE khác), chỉ thêm dòng mới; nên dùng một file cache cho train, preliminary test và
      mọi thí nghiệm SE. Ảnh lỗi không được lưu, lần chạy sau sẽ thử lại.
    - Tốc độ đo được khoảng 15 ms/ảnh trên CPU, tức vài phút cho 10.661 ảnh.

    Returns:
        DataFrame: các cột của ``df`` + 27 cột đặc trưng + ``error``, cùng thứ tự dòng với ``df``.
    """
    names = feature_names()
    columns = [*CACHE_KEYS, *names, "error"]
    store = _read_cache(cache_path, columns)
    same_se = (
        (store["cell_se"] == cell_se) & (store["dark_se"] == dark_se) & (store["keep"] == keep)
    )
    have = store[same_se & store["path"].isin(df["path"])]
    done = set(have["path"])

    todo = [path for path in pd.unique(df["path"]) if path not in done]
    rows = []
    for i, path in enumerate(todo):
        try:
            row = extract_features(path, cell_se=cell_se, dark_se=dark_se, keep=keep)
            row["error"] = ""
        except Exception as exc:  # ghi lại lỗi, không dừng cả bảng
            row = dict.fromkeys(names, np.nan)
            row["error"] = f"{type(exc).__name__}: {exc}"
        row.update(path=path, cell_se=cell_se, dark_se=dark_se, keep=keep)
        rows.append(row)
        if verbose and (i + 1) % 500 == 0:
            print(f"  đã trích {i + 1} / {len(todo)} ảnh")
    new = pd.DataFrame(rows, columns=columns)

    ok = new[new["error"] == ""]
    if cache_path is not None and len(ok):
        parts = [part for part in (store, ok) if len(part)]
        merged = pd.concat(parts, ignore_index=True).drop_duplicates(CACHE_KEYS, keep="last")
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(cache_path, index=False)

    parts = [part[["path", *names, "error"]] for part in (have, new) if len(part)]
    feats = pd.concat(parts, ignore_index=True) if parts else new[["path", *names, "error"]]
    feats[names] = feats[names].astype(np.float64)
    feats["error"] = feats["error"].fillna("")

    meta = df.drop(columns=[c for c in names + ["error"] if c in df.columns])
    return meta.merge(feats, on="path", how="left")


def compare_cell_se(
    df,
    cache_path=None,
    cell_se_values=(5, CELL_SE_SIZE),
    dark_se=DARK_SE_SIZE,
    keep_values=(CELL_KEEP,),
    low_circularity=0.6,
    verbose=True,
):
    """Bảng so sánh cách phân đoạn mask tế bào theo từng lớp cho báo cáo (b3_se_compare.csv).

    Mỗi cặp (``keep``, ``cell_se``) trích đặc trưng cả ``df`` (giữ nguyên ``dark_se``), rồi tính
    cho từng lớp: số ảnh, độ tròn trung bình, trung vị, % ảnh có độ tròn < ``low_circularity`` và
    nc_ratio trung bình. Ghi cả trung vị và % ảnh độ tròn thấp vì trung bình bị vài ảnh có mảnh
    tế bào khác dính vào kéo lệch (ảnh dính mảnh: độ tròn khoảng 0,43; ảnh bình thường khoảng
    0,85). Cột nc_ratio để thấy SE tế bào lớn không làm vùng đậm phình ra.

    Args:
        df: bảng ``data.list_images`` (cần cột ``path`` và ``cell_type``).
        cache_path: file cache dùng chung cho mọi cấu hình (xem ``extract_features_batch``).
        cell_se_values: các SE tế bào cần so sánh.
        dark_se: SE vùng đậm, giữ cố định.
        keep_values: các cách chọn vùng tế bào cần so sánh (``"largest"``, ``"thickest"``).
        low_circularity: ngưỡng độ tròn coi là "thấp" (nghi có mảnh dính).

    Returns:
        DataFrame, mỗi dòng một bộ (``keep``, ``cell_se``, lớp); ảnh lỗi không được tính.
    """
    low_col = f"% ảnh độ tròn < {low_circularity:g}".replace(".", ",")
    rows = []
    for keep in keep_values:
        for se in cell_se_values:
            feats = extract_features_batch(
                df, cache_path=cache_path, cell_se=se, dark_se=dark_se, keep=keep, verbose=verbose
            )
            feats = feats[feats["error"] == ""]
            for cell_type, group in feats.groupby("cell_type", sort=True):
                circ = group["circularity"]
                rows.append(
                    {
                        "keep": keep,
                        "cell_se": se,
                        "lớp": cell_type,
                        "số ảnh": len(group),
                        "độ tròn TB": circ.mean(),
                        "độ tròn trung vị": circ.median(),
                        low_col: 100 * (circ < low_circularity).mean(),
                        "nc_ratio TB": group["nc_ratio"].mean(),
                    }
                )
    return pd.DataFrame(rows)


def select_top_features(rank, pairs=(), n=8):
    """Lấy ``n`` đặc trưng đứng đầu bảng ``rank_features``, bỏ đặc trưng trùng thông tin.

    ``pairs`` là các cặp ``(a, b, r)`` có |r| lớn mà ``visualization.plot_correlation`` trả về.
    Đi theo thứ hạng, chỉ nhận một đặc trưng khi nó không trùng với đặc trưng nào ĐÃ NHẬN. Nhờ vậy
    hình boxplot không có hai ô gần như giống hệt nhau (ví dụ ``glcm_contrast_d1`` và
    ``glcm_contrast_d2``, r = 0,985), và một đặc trưng không bị bỏ chỉ vì trùng với một đặc trưng
    khác cũng đã bị bỏ.
    """
    linked = {}
    for a, b, _ in pairs:
        linked.setdefault(a, set()).add(b)
        linked.setdefault(b, set()).add(a)
    chosen = []
    for f in rank["feature"]:
        if not linked.get(f, set()) & set(chosen):
            chosen.append(f)
        if len(chosen) == n:
            break
    return chosen


def auc_robustness(df, columns=None, top=None, low_circularity=0.6, label_col="label"):
    """So AUC của từng đặc trưng trên mọi ảnh và sau khi bỏ ảnh độ tròn < ``low_circularity``.

    Kiểm tra xem kết luận "đặc trưng nào tách hai lớp tốt" có bị ảnh phân đoạn lỗi (mảnh tế bào
    khác dính vào) chi phối không. AUC = P(giá trị ở ALL > giá trị ở hem), tính như
    ``rank_features``. Chênh lệch nhỏ nghĩa là kết luận vững.

    Args:
        df: bảng đặc trưng đã ``fill_missing`` (nên dùng tập train, như khi xếp hạng).
        columns: danh sách đặc trưng; None = mọi cột đặc trưng.
        top: chỉ giữ ``top`` đặc trưng đứng đầu theo thứ hạng trên mọi ảnh; None = giữ hết.

    Returns:
        DataFrame theo thứ hạng: ``feature``, ``auc_all``, ``auc_clean``, ``delta`` và số ảnh bị
        bỏ ở cột ``n_removed`` (giống nhau mọi dòng).
    """
    columns = feature_columns(df) if columns is None else list(columns)
    low = df["circularity"] < low_circularity
    full = rank_features(df, columns=columns, label_col=label_col)
    clean = rank_features(df[~low], columns=columns, label_col=label_col)
    out = full[["feature", "auc"]].merge(
        clean[["feature", "auc"]], on="feature", suffixes=("_all", "_clean")
    )
    out["delta"] = out["auc_clean"] - out["auc_all"]
    out["n_removed"] = int(low.sum())
    return out.head(top) if top is not None else out


def feature_columns(df):
    """Tên các cột đặc trưng (số) trong ``df``, bỏ các cột thông tin như path, fold, label."""
    return [c for c in df.columns if c not in META_COLUMNS and pd.api.types.is_numeric_dtype(df[c])]


def fill_missing(df, columns=None, medians=None):
    """Điền NaN / ±inf bằng trung vị từng cột.

    Trung vị phải học trên tập train rồi dùng lại cho tập kiểm định / test (không rò rỉ):

        train, med = fill_missing(train)
        val, _ = fill_missing(val, medians=med)

    Returns:
        ``(bảng đã điền, Series trung vị đã dùng)``.
    """
    columns = feature_columns(df) if columns is None else list(columns)
    out = df.copy()
    out[columns] = out[columns].replace([np.inf, -np.inf], np.nan)
    if medians is None:
        medians = out[columns].median()
    out[columns] = out[columns].fillna(medians).fillna(0.0)  # cột toàn NaN -> 0
    return out, medians


def rank_features(df, columns=None, label_col="label"):
    """Xếp hạng đặc trưng theo mức tách hai lớp, kiểm định Mann–Whitney U (PDF 8.2).

    AUC = U / (n_ALL · n_hem) là xác suất một tế bào ALL ngẫu nhiên có giá trị lớn hơn một tế bào
    hem ngẫu nhiên. ``separation`` = |2·AUC − 1|: 0 = không tách, 1 = tách hoàn toàn.
    ``direction`` cho biết ALL lớn hơn hay nhỏ hơn hem.

    Returns:
        DataFrame cột feature, auc, separation, direction, p_value; sắp giảm dần theo separation.
    """
    columns = feature_columns(df) if columns is None else list(columns)
    columns = [c for c in columns if c != label_col]
    rows = []
    for c in columns:
        x_all = df.loc[df[label_col] == 1, c].dropna()
        x_hem = df.loc[df[label_col] == 0, c].dropna()
        if len(x_all) == 0 or len(x_hem) == 0:
            continue
        u, p = mannwhitneyu(x_all, x_hem, alternative="two-sided")
        auc = u / (len(x_all) * len(x_hem))
        rows.append(
            {
                "feature": c,
                "auc": auc,
                "separation": abs(2 * auc - 1),
                "direction": "ALL > hem" if auc > 0.5 else "ALL < hem",
                "p_value": p,
            }
        )
    table = pd.DataFrame(rows, columns=["feature", "auc", "separation", "direction", "p_value"])
    return table.sort_values("separation", ascending=False).reset_index(drop=True)
