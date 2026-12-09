"""
汉字轨迹渲染 — 触摸点序列 → 128×128 灰度图像 (OpenCV 加速)
"""

import numpy as np
import cv2


def render_strokes(
    points: list, canvas_size: int = 128, thickness: int = 6,
    *, draw_stroke_endpoints: bool = False,
):
    """
    将轨迹点渲染为灰度图像 (OpenCV 加速, 百倍于纯 Python)

    points: [(lcd_x, lcd_y, pen_state), ...]
      pen_state: 1=按下/移动, 0=抬笔
    canvas_size: 输出图像尺寸
    thickness: 笔迹粗细
    draw_stroke_endpoints: CASIA 将每笔末点标为抬笔。启用后先画末点再断笔，
      缩放范围仍仅由 pen_state=1 的点计算，与历史训练图像一致。

    Returns: (canvas_size, canvas_size) uint8 array (0=背景, 255=笔画)
    """
    img = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    valid = [(x, y) for x, y, pen in points if pen == 1]
    if not valid:
        return img

    xs = [p[0] for p in valid]
    ys = [p[1] for p in valid]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    w, h = max(1, xmax - xmin), max(1, ymax - ymin)

    target = int(canvas_size * 0.86)
    scale = target / max(w, h)
    ox = int((canvas_size - w * scale) / 2)
    oy = int((canvas_size - h * scale) / 2)

    def _map(x, y):
        nx = int((x - xmin) * scale + ox)
        ny = int((y - ymin) * scale + oy)
        return max(0, min(canvas_size - 1, nx)), max(0, min(canvas_size - 1, ny))

    prev = None
    r = max(1, thickness // 2)
    for x, y, pen in points:
        if pen == 0 and not draw_stroke_endpoints:
            prev = None           # 抬笔: 断开, 不画
            continue
        cur = _map(x, y)
        if prev is not None:
            cv2.line(img, prev, cur, 255, thickness, cv2.LINE_AA)
        else:
            cv2.circle(img, cur, r, 255, -1, cv2.LINE_AA)
        prev = cur if pen != 0 else None

    return img
