"""PoseRank V16。依多次偵測所得的關節相對位置與肢體方向搜尋。"""

import csv
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


_engines = {}


def close_detectors():
    """在 Python 關閉工作執行緒前釋放本張照片用到的模型。"""
    while _engines:
        _, engine = _engines.popitem()
        engine.close()


def detector(retry=False):
    if retry in _engines:
        return _engines[retry]

    import mediapipe as mp

    # OJ 會提供 POSE_MODEL。在自己的電腦也可以把模型放在程式旁。
    model = (
        Path(os.environ["POSE_MODEL"])
        if "POSE_MODEL" in os.environ
        else HERE / "pose_landmarker_lite.task"
    )
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
        num_poses=1,
        min_pose_detection_confidence=0.28 if retry else 0.5,
        min_pose_presence_confidence=0.32 if retry else 0.5,
    )
    engine = mp.tasks.vision.PoseLandmarker.create_from_options(options)
    _engines[retry] = engine
    return engine


def detect_view(rgb):
    import mediapipe as mp

    # 將旋轉後偵測到的點還原。水平鏡像由 distance 的四種對應方式處理。
    for turns in (0, 1, 3, 2):
        data = np.ascontiguousarray(np.rot90(rgb, turns))
        result = detector().detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=data)
        )
        if result.pose_landmarks:
            xy = np.array([(p.x, p.y) for p in result.pose_landmarks[0]])
            for _ in range(turns):
                xy = np.column_stack((1 - xy[:, 1], xy[:, 0]))
            # 水平和垂直座標都以影像高度為單位，減少不同畫幅造成的肢體比例變化。
            xy[:, 0] *= rgb.shape[1] / rgb.shape[0]
            return xy.ravel().tolist()
    return []


def fallback(rgb):
    """偵測困難時降低模型門檻，按可見度和關節位置排除不可信的骨架。"""
    import mediapipe as mp

    h, w = rgb.shape[:2]
    im = Image.fromarray(rgb)
    im.thumbnail((960, 960))
    arr = np.asarray(im)
    best, quality = [], 0
    for turns in (0, 1, 3, 2):
        data = np.ascontiguousarray(np.rot90(arr[:, ::-1], turns))
        result = detector(True).detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=data)
        )
        if not result.pose_landmarks:
            continue
        points = result.pose_landmarks[0]
        xy = np.array([(p.x, p.y) for p in points])
        for _ in range(turns):
            xy = np.column_stack((1 - xy[:, 1], xy[:, 0]))
        xy[:, 0] = 1 - xy[:, 0]
        # 鏡像偵測後將左右標記交換。
        swap = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9] + [
            j for i in range(11, 33, 2) for j in (i + 1, i)
        ]
        xy = xy[swap]
        body = xy[11:29]
        inside = np.all((body >= -0.08) & (body <= 1.08), axis=1).mean()
        vis = np.mean(
            [
                points[i].visibility or 0
                for i in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
            ]
        )
        if inside < 0.72 or vis < 0.48 or np.ptp(body, axis=0).max() < 0.18:
            continue
        if vis * inside > quality:
            quality = vis * inside
            xy[:, 0] *= w / h
            best = xy.ravel().tolist()
        if quality > 0.86:
            break
    return best


# 只取鼻、肩、肘、腕、髖、膝、踝與腳尖，避免臉部密集座標主導距離。
POINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]
SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13]
START = [1, 2, 3, 4, 7, 8, 9, 10, 1, 2]
END = [3, 4, 5, 6, 9, 10, 11, 12, 7, 8]
TOP_K = 45


def normalize(vectors):
    xy = np.asarray(vectors, dtype=np.float32).reshape(-1, 33, 2)[:, POINTS].copy()
    xy -= xy[:, :13].mean(axis=1, keepdims=True)
    scale = np.sqrt((xy[:, :13] ** 2).sum(axis=2).mean(axis=1))
    return xy / np.maximum(scale[:, None, None], 1e-6)


def describe(xy):
    # 方向向量的內積反映手肘與膝蓋彎曲程度，極短肢段降低權重。
    bones = xy[:, END] - xy[:, START]
    unit = bones / np.maximum(np.linalg.norm(bones, axis=2, keepdims=True), 0.18)
    bends = (unit[:, [0, 1, 4, 5]] * unit[:, [2, 3, 6, 7]]).sum(axis=2)
    # 手腕、腳踝和頭部的間距協助辨別雙手合十、雙腿分開等動作。
    gaps = np.linalg.norm(
        xy[:, [5, 11, 5, 6, 5, 6, 5, 6]] - xy[:, [6, 12, 0, 0, 11, 12, 12, 11]], axis=2
    )
    return tuple(
        np.ascontiguousarray(a, dtype=np.float32) for a in (xy, unit, bends, gaps)
    )


@lru_cache(maxsize=1)
def load_features(feature_path):
    """只索引完整的 33 點骨架。每張圖保留一至四組，檔名只出現一次。"""
    names, poses, mapping = [], [], []
    descriptors, descriptor_valid = [], []
    with open(feature_path, encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        pose_columns = [f"pose_{i}" for i in range(128)]
        has_descriptor = len(header) >= 129 and header[-128:] == pose_columns
        pose_width = 128 if has_descriptor else 0
        coordinate_width = len(header) - 1 - pose_width
        n = coordinate_width // 66
        if n < 1 or n > 4 or coordinate_width != n * 66:
            raise ValueError("特徵欄位數錯誤")
        descriptor_start = 1 + coordinate_width
        for row in rows:
            if len(row) != len(header):
                continue
            indexes = []
            for start in range(1, 1 + n * 66, 66):
                fields = row[start : start + 66]
                if not all(fields):
                    continue
                pts = np.asarray(fields, dtype=np.float32)
                if (
                    not np.isfinite(pts).all()
                    or np.ptp(pts.reshape(33, 2), axis=0).max() < 1e-6
                ):
                    continue
                indexes.append(len(poses))
                poses.append(pts)
            if indexes:
                names.append(row[0])
                mapping.append(indexes + [-1] * (n - len(indexes)))
                if has_descriptor:
                    try:
                        vector = np.asarray(row[descriptor_start:descriptor_start + 128], dtype=np.float32)
                    except (TypeError, ValueError):
                        vector = np.zeros(128, dtype=np.float32)
                    norm = float(np.linalg.norm(vector))
                    valid = bool(np.isfinite(vector).all() and norm > 1e-8)
                    descriptors.append(vector / norm if valid else np.zeros(128, dtype=np.float32))
                    descriptor_valid.append(valid)
    if not names:
        return [], None, None
    index = (describe(normalize(poses)), np.asarray(mapping, dtype=np.int32).T)
    descriptor_index = None
    if has_descriptor:
        descriptor_index = (
            np.asarray(descriptors, dtype=np.float32),
            np.asarray(descriptor_valid, dtype=bool),
        )
    return names, index, descriptor_index


def lengths(x):
    return np.sqrt(x[..., 0] ** 2 + x[..., 1] ** 2)


def distance(t, gallery):
    """分別測試水平鏡像及左右點位交換，處理側身或背向時的左右辨識差異。"""
    best = np.full(len(gallery[0]), np.inf, dtype=np.float32)
    for pose in (t, t[:, SWAP]):
        for sign in (1, -1):
            xy, unit, bends, gaps = describe(
                pose * np.array([sign, 1], dtype=np.float32)
            )
            position = lengths(gallery[0] - xy).clip(max=1.6).mean(axis=1)
            direction = lengths(gallery[1] - unit).mean(axis=1)
            angle = np.abs(gallery[2] - bends).mean(axis=1)
            spread = np.abs(gallery[3] - gaps).clip(max=1.6).mean(axis=1)
            best = np.minimum(
                best, 1 * position + 0.38 * direction + 0.2 * angle + 0.16 * spread
            )
    return best


def choose_count(sorted_scores):
    """只有排名附近有明顯距離斷層時才調整回傳張數。"""
    if len(sorted_scores) < 60:
        return min(TOP_K, len(sorted_scores))
    gaps = np.diff(sorted_scores)
    k = np.arange(32, 59)
    # 越偏離預設的 45 張，要求的距離斷層越大。
    strength = gaps[k - 1] / (1 + np.abs(k - TOP_K) / 12)
    j = int(np.argmax(strength))
    if strength[j] > max(0.008, 3.2 * np.median(gaps[20:70])):
        return int(k[j])
    return TOP_K


def unsupported(scores):
    """所有偵測結果都與最近鄰相距很遠，且前幾名和後段距離相近，才拒絕匹配。"""
    if scores.shape[1] < 90:
        return False
    closest = np.partition(scores, (0, 4, 89), axis=1)
    return bool(
        np.all((closest[:, 0] > 0.79) & (closest[:, 4] > 0.84 * closest[:, 89]))
    )


def neighbor_cost(xy, direct):
    """比較候選之間的姿勢，以共同近鄰輔助重排，避免孤立候選影響整體排名。"""

    def embed(x):
        coords, bones, angles, spans = describe(x)
        return np.concatenate(
            (
                coords.reshape(len(x), -1),
                0.64 * bones.reshape(len(x), -1),
                0.55 * angles,
                0.45 * spans,
            ),
            axis=1,
        )

    ref = embed(xy)
    norms = np.sum(ref * ref, axis=1)
    d2 = np.full((len(xy), len(xy)), np.inf)
    for perm in (xy, xy[:, SWAP]):
        for sign in (1, -1):
            alt = embed(perm * [sign, 1])
            trial = (
                norms[:, None] + np.sum(alt * alt, axis=1)[None, :] - 2 * (ref @ alt.T)
            )
            d2 = np.minimum(d2, trial)
    if len(xy) < 3:
        return np.tile(direct, (3, 1))
    np.fill_diagonal(d2, np.inf)
    # 同時比較緊密的局部姿勢群與較廣的近鄰，保留不同密度的候選。
    costs = []
    for size, step in ((18, 0.62), (8, 0.72), (32, 0.72)):
        k = min(size, len(xy) - 1)
        ids = np.argpartition(d2, k - 1, axis=1)[:, :k]
        local = np.take_along_axis(d2, ids, axis=1)
        probs = np.exp(-local / np.maximum(local.mean(1, keepdims=True), 1e-6))
        probs /= probs.sum(1, keepdims=True)
        cost = direct.copy()
        for _ in range(2):
            cost = (1 - step) * direct + step * (probs * cost[ids]).sum(1)
        costs.append(cost)
    return np.stack(costs)


def score_views(views, index):
    gallery, mapping = index[1]
    inputs = normalize(views)
    scores = np.stack([distance(t[None], gallery) for t in inputs])
    # 每組查詢逐一比對圖庫最多四組骨架，缺失的偵測保留空位。
    cost = scores[:, mapping]
    cost[:, mapping < 0] = np.inf
    return cost, inputs


def small_rotation(t, gallery):
    """估計輕微相機傾角，僅校正小範圍，保留姿勢本身的方向。"""
    coords, vectors, bends, gaps = gallery
    best = np.full(len(coords), np.inf, dtype=np.float32)
    torso = coords[:, :13]
    for pose in (t, t[:, SWAP]):
        for sign in (1, -1):
            xy, unit, flex, spread = describe(
                pose * np.array([sign, 1], dtype=np.float32)
            )
            body = xy[:, :13]
            dot = (body * torso).sum((1, 2))
            cross = (
                body[:, :, 0] * torso[:, :, 1] - body[:, :, 1] * torso[:, :, 0]
            ).sum(1)
            angle = np.arctan2(cross, dot).clip(-0.14, 0.14)
            c = np.cos(angle)[:, None]
            s = np.sin(angle)[:, None]

            def diff(a, b):
                dx = a[:, :, 0] * c - a[:, :, 1] * s - b[:, :, 0]
                dy = a[:, :, 0] * s + a[:, :, 1] * c - b[:, :, 1]
                return np.sqrt(dx**2 + dy**2)

            position = diff(xy, coords).clip(max=1.6).mean(1)
            direction = diff(unit, vectors).mean(1)
            bend = np.abs(bends - flex).mean(1)
            gap = np.abs(gaps - spread).clip(max=1.6).mean(1)
            d = position + 0.38 * direction + 0.14 * bend + 0.16 * gap
            # 需要轉得越多才吻合，所付的距離代價越高。
            best = np.minimum(best, d + 0.14 * np.abs(angle))
    return best


def align(cost, inputs, index):
    """先用原距離篩選，再針對近鄰微調，避免全圖庫重算。"""
    gallery, mapping = index[1]
    limit = min(300, cost.shape[2])
    rough = cost.min(1)
    score = 0.70 * rough.mean(0) + 0.30 * rough.min(0)
    pool = np.argpartition(score, limit - 1)[:limit]
    ids = mapping[:, pool]
    group = tuple(a[ids.ravel()] for a in gallery)
    fitted = np.stack(
        [small_rotation(x[None], group).reshape(ids.shape) for x in inputs]
    )
    out = cost.copy()
    out[:, :, pool] = np.where(
        ids[None] >= 0, np.minimum(cost[:, :, pool], fitted), np.inf
    )
    return out


def merge(cost, inputs):
    # 主要採用最相似的骨架，其次採用第二相似的骨架，避免其餘失準的視角拉高距離。
    best = cost.min(1)
    second = np.partition(cost, 1, axis=1)[:, 1] if cost.shape[1] > 1 else best
    second = np.where(np.isfinite(second), second, best)
    scores = (0.82 * best + 0.18 * second).astype(np.float64)
    if unsupported(scores):
        return None
    k = min(8, scores.shape[1])
    local = np.partition(scores, k - 1, axis=1)[:, :k].mean(1)
    # 偏好有圖庫近鄰支持且和其他偵測接近的查詢骨架。
    desc = describe(inputs)
    agreement = np.median([distance(x[None], desc) for x in inputs], axis=1)
    logits = (
        -(local - local.min()) / 0.15
        - np.minimum(agreement - agreement.min(), 0.75) / 0.70
    )
    weights = np.exp(logits)
    weights /= weights.sum()
    direct = weights @ scores
    near = np.argsort(direct)[:150]
    means = (cost[:, :, near] * weights[:, None, None]).sum(0)
    orient = means.argmin(0)
    return near, direct[near], scores[:, near].min(0), orient


def rerank(merged, index):
    if merged is None:
        return None
    near, direct, minimum, orient = merged
    gallery, mapping = index[1]
    selected = mapping[orient, near]
    subset = tuple(a[selected] for a in gallery)
    size = min(len(near), 10)
    d = np.array([distance(subset[0][i : i + 1], subset) for i in range(size)])
    # 以最近的十張圖投票，再依鄰近骨架之間的距離調整後段排名。
    cohesion = np.median(d[:, :size], axis=1)
    votes = np.exp(
        -(direct[:size] - direct[0]) / 0.12 - (cohesion - cohesion.min()) / 0.23
    )
    consensus = np.average(d, axis=0, weights=votes)
    alpha = 0.48 * min(1.0, direct[0] / 0.4)
    base = (1 - alpha) * direct + alpha * consensus
    support = neighbor_cost(subset[0], base)
    return near, base, support, direct, minimum


def ordered(pack, bonus):
    if pack is None:
        return np.empty(0, dtype=int), 0
    near, base, support, direct, minimum = pack
    local = 0.80 * support[0] + 0.20 * support[1]
    correction = (direct - minimum) * np.clip(1 - minimum / 0.60, 0, 1)
    combined = 0.28 * base + 0.72 * local - bonus * correction
    order = np.argsort(combined)
    keep = np.argsort(base)[:10]
    tail = order[~np.isin(order, keep)]
    count = choose_count(combined[order] / 1.3)
    return near[np.concatenate((keep, tail))], count


def both(groups, index):
    """保留原取景的排序，也計算加入兩種人物取景與小角度校正後的排序。"""
    original, extra = groups
    views = original + [v for v in extra if v]
    if not views or not index[0]:
        return ordered(None, 0), ordered(None, 0)
    cost, inputs = score_views(views, index)
    n = len(original)
    basic = rerank(merge(cost[:n], inputs[:n]), index) if n else None
    tuned = rerank(merge(align(cost, inputs, index), inputs), index)
    return ordered(basic, 0.55), ordered(tuned, 0.18)


def fuse(orders, total, weight=0.15, smooth=10, protected=10):
    """保留校正後前十名，其餘用兩個排序的加權倒數名次排序。"""
    (old, old_n), (new, n) = orders
    if not n or not old_n:
        return new[:n]
    # 用名次融合兩種不同的比對，避免兩邊數值尺度不同。
    score = np.zeros(total)
    score[new] = (1 - weight) / (smooth + np.arange(len(new)))
    score[old] += weight / (smooth + np.arange(len(old)))
    head = new[:protected]
    score[head] = -1
    tail = np.argsort(-score, kind="stable")[: max(0, n - len(head))]
    return np.concatenate((head, tail))[:n]


def rescue(rgb):
    """僅在原先偵測全部失敗時重試。加上留白並嘗試不同傾角。"""
    import mediapipe as mp

    h, w = rgb.shape[:2]
    side = int(max(w, h) * 1.24)
    x0, y0 = (w - side) / 2, (h - side) / 2
    canvas = Image.fromarray(rgb).transform(
        (512, 512),
        Image.Transform.EXTENT,
        (x0, y0, x0 + side, y0 + side),
        resample=Image.Resampling.BILINEAR,
        fillcolor=(135, 135, 135),
    )
    for deg in (0, 45, -45, 135, -135, 90, 180, -90):
        im = canvas.rotate(
            deg, resample=Image.Resampling.BILINEAR, fillcolor=(135, 135, 135)
        )
        data = np.ascontiguousarray(np.asarray(im))
        res = detector(True).detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=data)
        )
        if not res.pose_landmarks:
            continue
        pts = res.pose_landmarks[0]
        vis = np.mean([pts[j].visibility or 0 for j in POINTS])
        if vis < 0.58:
            continue
        theta = np.radians(deg)
        c, s = np.cos(theta), np.sin(theta)
        xy = np.array([(p.x, p.y) for p in pts])
        xy = ((xy - 0.5) @ np.array([[c, s], [-s, c]]) + 0.5) * side + [x0, y0]
        body = xy[POINTS] / [w, h]
        if np.all((body >= -0.1) & (body <= 1.1), axis=1).mean() < 0.8:
            continue
        if np.ptp(body, axis=0).max() < 0.22:
            continue
        return (xy / h).ravel().tolist()
    return []


def padded(rgb, mirrored=False):
    """改變背景邊界，重新推估關節。座標會在比較前去除平移及尺度。"""
    h, w = rgb.shape[:2]
    factor = 1.20 if mirrored else 1.13
    width, height = (round(factor * w), round(factor * h))
    # 將畫面略往正方形調整，並限制偵測的輸入大小。
    side = max(width, height)
    width, height = (
        round(0.55 * width + 0.45 * side),
        round(0.55 * height + 0.45 * side),
    )
    ratio = 768 / side
    cw, ch = max(1, round(ratio * width)), max(1, round(ratio * height))
    iw, ih = max(1, round(ratio * w)), max(1, round(ratio * h))
    img = Image.fromarray(rgb).resize((iw, ih), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (cw, ch), (147, 147, 147))
    canvas.paste(img, ((cw - iw) // 2, (ch - ih) // 2))
    a = np.asarray(canvas)
    return detect_view(a[:, ::-1] if mirrored else a)


def scan(rgb):
    """照原尺寸與加邊後各測兩次，另外記下原圖座標，供局部重新取景。"""
    h, w = rgb.shape[:2]
    original = []
    boxes = []
    for mirrored in (False, True):
        view = detect_view(rgb[:, ::-1] if mirrored else rgb)
        if not view:
            continue
        original.append(view)
        points = np.asarray(view).reshape(-1, 2)[POINTS] * h
        if mirrored:
            points[:, 0] = w - points[:, 0]
        inside = (points >= [-0.12 * w, -0.12 * h]) & (points <= [1.12 * w, 1.12 * h])
        if inside.all(axis=1).sum() >= 12:
            boxes.append([points.min(axis=0), points.max(axis=0)])
    if not original:
        extra = fallback(rgb) or rescue(rgb)
        if extra:
            original = [extra]
    original.extend(p for p in (padded(rgb), padded(rgb, True)) if p)
    # 用原圖兩個方向的估計框決定人物中心，避免留白過多影響偵測。
    center = np.array([w, h]) * 0.5
    size = float(max(h, w))
    if boxes:
        low, high = np.median(boxes, axis=0)
        span = float(max(high - low))
        if 0.16 * size <= span <= 1.25 * size:
            center = (low + high) * 0.5
            size = span
    return original, center, size


def focus_view(im, center, span, zoom, degrees, mirror):
    """重新取景後重新做偵測，最後將旋轉角度還原，保持姿勢在畫面中的方向。"""
    side = 640
    scale = span * zoom / side
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    mat = rot * scale
    offset = center - (mat @ np.array([side / 2, side / 2]))
    params = np.column_stack((mat, offset)).ravel()
    crop = im.transform(
        (side, side),
        Image.Transform.AFFINE,
        tuple(params),
        resample=Image.Resampling.BILINEAR,
        fillcolor=(150, 150, 150),
    )
    data = np.asarray(crop)
    view = detect_view(data[:, ::-1] if mirror else data)
    if not view:
        return []
    xy = np.asarray(view).reshape(-1, 2)
    if mirror:
        xy[:, 0] = 1.0 - xy[:, 0]
    body = xy[POINTS]
    if np.logical_and(body >= -0.12, body <= 1.12).all(axis=1).sum() < 12:
        return []
    return ((xy - 0.5) @ rot.T + 0.5).ravel().tolist()


FOCUS = ((1.28, 9, False), (1.28, -9, True))


def collect_views(rgb):
    orig, center, span = scan(rgb)
    image = Image.fromarray(rgb)
    extra = [focus_view(image, center, span, *config) for config in FOCUS]
    return orig, extra


def rank(groups, index):
    if not index[0] or index[1] is None:
        return []
    base_order = np.asarray(fuse(both(groups, index), len(index[0])), dtype=np.int32)
    if not len(base_order):
        return []

    # A modest descriptor prior complements, rather than replaces, V16's multi-view graph order.
    if index[2] is not None:
        vectors, valid = index[2]
        anchor_positions = np.arange(min(10, len(base_order)))
        anchors = base_order[anchor_positions]
        anchor_weights = np.power(1.0 + anchor_positions.astype(np.float32), -1)
        keep = valid[anchors]
        anchors = anchors[keep]
        anchor_weights = anchor_weights[keep]
        if len(anchors) >= 3:
            anchor_weights /= anchor_weights.sum()
            direction = np.average(vectors[anchors], axis=0, weights=anchor_weights)
            norm = float(np.linalg.norm(direction))
            if np.isfinite(norm) and norm > 1e-8:
                direction /= norm
                eligible = np.flatnonzero(valid)
                similarity = vectors[eligible] @ direction
                descriptor_order = eligible[np.argsort(-similarity, kind="stable")[:45]]

                limit = len(base_order)
                scores = np.zeros(len(index[0]), dtype=np.float32)
                scores[base_order] += 0.55 / (10.0 + np.arange(len(base_order)))
                scores[descriptor_order] += 0.45 / (10.0 + np.arange(len(descriptor_order)))

                # Keep V16's protected high-confidence head; fuse only the remaining ranks.
                protected = min(10, limit)
                head = base_order[:protected]
                blocked = np.zeros(len(index[0]), dtype=bool)
                blocked[head] = True
                tail = np.flatnonzero(scores > 0)
                tail = tail[~blocked[tail]]
                tail = tail[np.argsort(-scores[tail], kind="stable")]
                base_order = np.concatenate((head, tail[:limit - protected]))
    return [index[0][int(j)] for j in base_order]


def query(image_path: str, feature_path: str) -> list[str]:
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    try:
        groups = collect_views(rgb)
    finally:
        close_detectors()
    if not groups[0] and not any(groups[1]):
        return []
    return rank(groups, load_features(feature_path))


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("請輸入查詢圖片路徑")
    print(query(sys.argv[1], HERE / "features.csv"))
