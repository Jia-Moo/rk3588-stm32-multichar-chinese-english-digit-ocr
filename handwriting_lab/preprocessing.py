"""将浏览器笔画转换成各模型的原训练输入；坐标不依赖开发板。"""
from __future__ import annotations

import base64
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

TRAJECTORY_MAX_POINTS = 768
MULTI_CANVAS_SHAPE = (256, 640)


def validate_strokes(strokes):
    if not isinstance(strokes, list) or len(strokes) > 256:
        raise ValueError("笔画格式错误或笔画过多（最多256笔）。")
    total = 0
    clean = []
    for stroke in strokes:
        if not isinstance(stroke, list) or not stroke:
            raise ValueError("每一笔必须包含至少一个坐标点。")
        total += len(stroke)
        if total > 20000:
            raise ValueError("书写点数过多，请分段识别（最多20000点）。")
        points = []
        for point in stroke:
            if not isinstance(point, dict):
                raise ValueError("坐标点格式错误。")
            try:
                x, y = float(point["x"]), float(point["y"])
                p, t = float(point.get("p", .5)), float(point.get("t", 0))
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ValueError("坐标点必须包含有效的x、y。") from error
            if not all(math.isfinite(v) for v in (x, y, p, t)) or not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= p <= 1):
                raise ValueError("坐标与压力必须在0～1之间，且不能包含非有限值。")
            points.append({"x": x, "y": y, "p": p, "t": t})
        clean.append(points)
    return clean


def points_from_strokes(strokes, canvas=128):
    points = []
    for stroke in strokes:
        for point in stroke:
            points.append((point["x"] * (canvas - 1), point["y"] * (canvas - 1), 1))
        if stroke:
            points.append((stroke[-1]["x"] * (canvas - 1), stroke[-1]["y"] * (canvas - 1), 0))
    return points


def render_single(strokes, size=128, thickness=3):
    image = np.zeros((size, size), dtype=np.uint8)
    points = points_from_strokes(strokes, canvas=size)
    valid = [(x, y) for x, y, pen in points if pen]
    if not valid:
        return image
    xs, ys = zip(*valid)
    xmin, ymin = min(xs), min(ys)
    width, height = max(1, max(xs) - xmin), max(1, max(ys) - ymin)
    scale = int(size * .86) / max(width, height)
    ox, oy = int((size - width * scale) / 2), int((size - height * scale) / 2)
    previous = None
    for x, y, pen in points:
        if not pen:
            previous = None
            continue
        current = (int(np.clip((x - xmin) * scale + ox, 0, size - 1)),
                   int(np.clip((y - ymin) * scale + oy, 0, size - 1)))
        if previous is None:
            cv2.circle(image, current, max(1, thickness // 2), 255, -1, cv2.LINE_AA)
        else:
            cv2.line(image, previous, current, 255, thickness, cv2.LINE_AA)
        previous = current
    return image


def render_multi(strokes):
    image = np.zeros(MULTI_CANVAS_SHAPE, dtype=np.uint8)
    height, width = image.shape
    for stroke in strokes:
        previous = None
        for point in stroke:
            current = (round(point["x"] * (width - 1)), round(point["y"] * (height - 1)))
            if previous is None:
                cv2.circle(image, current, 1, 255, -1, cv2.LINE_AA)
            else:
                cv2.line(image, previous, current, 255, 3, cv2.LINE_AA)
            previous = current
    return image


def render_assigned_glyph(glyph):
    """把以画布长边归一化的分字笔迹还原到多字画布上。"""
    height, width = MULTI_CANVAS_SHAPE
    scale = max(height - 1, width - 1)
    return render_multi([[{"x": p["x"] * scale / (width - 1), "y": p["y"] * scale / (height - 1)}
                          for p in stroke] for stroke in glyph])


def _clip_stroke_segment(start, end, bounds):
    """返回线段在字框内的参数区间，保留原坐标精度。"""
    enter, leave = 0., 1.
    for a, b, low, high in zip(start, end, bounds[:2], bounds[2:]):
        delta = b - a
        if delta == 0:
            if not low <= a <= high:
                return None
            continue
        near, far = sorted(((low - a) / delta, (high - a) / delta))
        enter, leave = max(enter, near), min(leave, far)
        if enter > leave:
            return None
    return enter, leave


def strokes_in_box(strokes, box, image_shape):
    """裁剪字框内的真实笔迹，保留笔顺、断笔和画布的宽高比例。"""
    height, width = image_shape[:2]
    bounds = (max(0, box[0]), max(0, box[1]), min(width - 1, box[2]), min(height - 1, box[3]))
    scale = max(width - 1, height - 1)
    parts = []
    for stroke in strokes:
        points = [(p["x"] * (width - 1), p["y"] * (height - 1)) for p in stroke]
        if len(points) == 1:
            x, y = points[0]
            if bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]:
                parts.append([points[0]])
            continue
        fragment = []
        for start, end in zip(points, points[1:]):
            interval = _clip_stroke_segment(start, end, bounds)
            if interval is None:
                if fragment:
                    parts.append(fragment)
                    fragment = []
                continue
            enter, leave = interval
            if not fragment:
                fragment = [tuple(a + enter * (b - a) for a, b in zip(start, end))]
            if leave > enter:
                fragment.append(tuple(a + leave * (b - a) for a, b in zip(start, end)))
            if leave < 1:
                parts.append(fragment)
                fragment = []
        if fragment:
            parts.append(fragment)
    return [[{"x": min(1., max(0., x / scale)), "y": min(1., max(0., y / scale))}
             for x, y in part] for part in parts]


def _paper(strokes, size, thickness):
    image = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(image)
    for stroke in strokes:
        points = [(p["x"] * (size - 1), p["y"] * (size - 1)) for p in stroke]
        if not points:
            continue
        draw.line(points, fill=0, width=thickness)
        for x, y in points:
            r = thickness // 2
            draw.ellipse((x - r, y - r, x + r, y + r), fill=0)
    return image


def digit28(strokes):
    ink = ImageOps.invert(_paper(strokes, 280, 18))
    bbox = ink.getbbox()
    if bbox is None:
        raise ValueError("请先写一个数字或字母。")
    crop = ink.crop(bbox)
    scale = 20 / max(crop.size)
    width, height = max(1, int(crop.width * scale)), max(1, int(crop.height * scale))
    resized = crop.resize((width, height), Image.Resampling.LANCZOS)
    result = Image.new("L", (28, 28), 0)
    result.paste(resized, ((28 - width) // 2, (28 - height) // 2))
    return np.asarray(result).copy()


def digit8(strokes):
    # 与课程桌面画板相同：360像素画布、22像素笔画、6列×8行字形框。
    ink = ImageOps.invert(_paper(strokes, 360, 22))
    bounds = ink.point(lambda p: 255 if p > 12 else 0).getbbox()
    if bounds is None:
        raise ValueError("请先写一个数字。")
    crop = ink.crop(bounds)
    scale = min(192 / crop.width, 256 / crop.height)
    size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    fitted = crop.resize(size, Image.Resampling.LANCZOS)
    centered = Image.new("L", (256, 256), 0)
    centered.paste(fitted, ((256 - size[0]) // 2, (256 - size[1]) // 2))
    return np.asarray(centered.resize((8, 8), Image.Resampling.BOX), dtype=np.float64) * (16 / 255)


def trajectory_features(strokes, max_len=TRAJECTORY_MAX_POINTS):
    strokes = validate_strokes(strokes)
    if not strokes:
        raise ValueError("轨迹为空，请先书写。")
    if len(strokes) > max_len:
        raise ValueError("笔画数超过轨迹长度，无法保留真实笔顺。")
    from vendor.hanzi_model import points_to_seq_features
    return points_to_seq_features(points_from_strokes(strokes), max_len=max_len)


def _stroke_anchors(stroke, tolerance):
    if len(stroke) < 3:
        return np.arange(len(stroke))
    if np.array_equal(stroke[0], stroke[-1]):
        # 闭合笔画先在离起点最远处拆开，避免整笔缩成重合的首尾点。
        distances = np.linalg.norm(stroke - stroke[0], axis=1)
        pivot = int(np.argmax(distances))
        if distances[pivot] <= tolerance:
            return np.array([0, len(stroke) - 1])
        first = _stroke_anchors(stroke[:pivot + 1], tolerance)
        second = _stroke_anchors(stroke[pivot:], tolerance)
        return np.r_[first[:-1], pivot + second]

    corners = cv2.approxPolyDP(np.ascontiguousarray(stroke), tolerance, False).reshape(-1, 2)
    indices = [0]
    for corner in corners[1:-1]:
        start = indices[-1] + 1
        matches = np.flatnonzero(np.all(stroke[start:-1] == corner, axis=1))
        indices.append(start + int(matches[0]))
    return np.array([*indices, len(stroke) - 1])


def _allocate_segment_points(count, capacities, lengths):
    allocated = np.zeros_like(capacities)
    while count:
        remaining = capacities - allocated
        weights = np.where(remaining > 0, lengths, 0.)
        if not weights.any():
            weights = remaining
        quotas = count * weights / weights.sum()
        proposed = np.floor(quotas).astype(int)
        remainder = count - proposed.sum()
        proposed[np.argsort(-(quotas - proposed), kind="stable")[:remainder]] += 1
        added = np.minimum(proposed, remaining)
        allocated += added
        count -= int(added.sum())
    return allocated


def _segment_points(arc, start, end, count):
    if count == end - start - 1:
        return range(start + 1, end)
    if arc[end] == arc[start]:
        return np.rint(np.linspace(start, end, count + 2)[1:-1]).astype(int)

    positions = np.linspace(arc[start], arc[end], count + 2)[1:-1]
    right = np.clip(np.searchsorted(arc, positions), start + 1, end - 1)
    left = np.maximum(right - 1, start + 1)
    nearest = np.where(abs(arc[left] - positions) < abs(arc[right] - positions), left, right)
    indices = []
    previous = start
    for i, index in enumerate(nearest):
        # 保持顺序，并给后续点留足位置，避免选到重复索引。
        previous = max(previous + 1, min(int(index), end - (count - i)))
        indices.append(previous)
    return indices


def limit_traj_only_points(features, mask, length, *, threshold=96, target=64):
    """超出指定阈值时降采样，优先保留每笔首尾和转折。"""
    if length <= threshold:
        return features, mask

    starts = np.flatnonzero(features[:length, 5])
    strokes = np.split(features[:length, :2], starts[1:])
    # 笔画极多时允许超出目标，避免为凑点数丢掉整笔或首尾。
    target = max(target, sum(min(2, len(stroke)) for stroke in strokes))
    if target >= length:
        return features, mask

    tolerance = 0.8 * 2 / 127
    anchors = [_stroke_anchors(stroke, tolerance) for stroke in strokes]
    while sum(map(len, anchors)) > target:
        tolerance *= 2
        anchors = [_stroke_anchors(stroke, tolerance) for stroke in strokes]

    arcs = [np.r_[0., np.cumsum(np.linalg.norm(np.diff(stroke, axis=0), axis=1), dtype=np.float64)]
            for stroke in strokes]
    segments = [(i, start, end) for i, indices in enumerate(anchors)
                for start, end in zip(indices[:-1], indices[1:]) if end - start > 1]
    capacities = np.array([end - start - 1 for _, start, end in segments], dtype=int)
    lengths = np.array([arcs[i][end] - arcs[i][start] for i, start, end in segments])
    allocation = _allocate_segment_points(target - sum(map(len, anchors)), capacities, lengths)
    chosen = [indices.tolist() for indices in anchors]
    for (i, start, end), count in zip(segments, allocation):
        if count:
            chosen[i].extend(_segment_points(arcs[i], start, end, count))

    limited = np.zeros_like(features)
    limited[:target, :2] = np.concatenate([stroke[sorted(indices)] for stroke, indices in zip(strokes, chosen)])
    limited[1:target, 2:4] = np.diff(limited[:target, :2], axis=0)
    limited[:target, 4] = 1
    boundaries = np.cumsum([0, *map(len, chosen)])
    limited[boundaries[:-1], 5] = 1
    limited[boundaries[1:] - 1, 6] = 1
    limited[:target, 7] = np.linspace(0, 1, target, dtype=np.float32)
    return limited, np.arange(len(mask)) < target


def png_url(image, maximum=255):
    array = np.uint8(np.clip(np.asarray(image), 0, maximum) * (255 / maximum))
    ok, encoded = cv2.imencode(".png", array)
    if not ok:
        raise RuntimeError("图像预览生成失败。")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")
