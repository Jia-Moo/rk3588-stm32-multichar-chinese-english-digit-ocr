"""少量可追溯的人工轨迹，用于检查数据流，不代表识别准确率基准。"""
from __future__ import annotations

import math


def line(x1, y1, x2, y2, count=32):
    return [{"x": x1 + (x2 - x1) * i / (count - 1),
             "y": y1 + (y2 - y1) * i / (count - 1),
             "p": 0.5, "t": float(i * 10)} for i in range(count)]


def oval(cx=0.5, cy=0.5, rx=0.24, ry=0.35, count=100):
    return [[{"x": cx + rx * math.sin(i * 2 * math.pi / (count - 1)),
              "y": cy + ry * math.cos(i * 2 * math.pi / (count - 1)),
              "p": 0.5, "t": float(i * 10)} for i in range(count)]]


ZERO = oval()
ONE = [line(0.5, 0.15, 0.5, 0.85)]
LETTER_A = [line(0.2, 0.85, 0.5, 0.15), line(0.5, 0.15, 0.8, 0.85),
            line(0.35, 0.55, 0.65, 0.55)]
LETTER_a = oval(0.47, 0.58, 0.22, 0.25) + [line(0.7, 0.33, 0.7, 0.85)]
TEN = [line(0.2, 0.43, 0.8, 0.43), line(0.5, 0.15, 0.5, 0.85)]
ZHONG = [line(0.25, 0.3, 0.25, 0.65),
         line(0.25, 0.3, 0.75, 0.3) + line(0.75, 0.3, 0.75, 0.65)[1:],
         line(0.25, 0.65, 0.75, 0.65), line(0.5, 0.15, 0.5, 0.9)]
WANG = [line(0.25, 0.2, 0.75, 0.2), line(0.3, 0.5, 0.7, 0.5),
        line(0.5, 0.2, 0.5, 0.8), line(0.2, 0.8, 0.8, 0.8)]


def multi(*characters):
    """将单字轨迹分布到640×256画板，保持单字几何比例。"""
    result = []
    count = len(characters)
    width = min(0.34, 0.85 / max(1, count))
    for index, strokes in enumerate(characters):
        center_x = (index + 0.5) / count
        for stroke in strokes:
            result.append([{**point,
                            "x": center_x + (point["x"] - 0.5) * width,
                            "y": point["y"]} for point in stroke])
    return result


MULTI = multi(TEN, ZHONG, WANG)
