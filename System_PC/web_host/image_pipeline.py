from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def render_strokes(points: list[tuple[int, int, int]], canvas_size: int = 128, thickness: int = 6) -> np.ndarray:
    img = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    valid = [(x, y) for x, y, pen in points if pen == 1]
    if not valid:
        return img

    xs = [point[0] for point in valid]
    ys = [point[1] for point in valid]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    width = max(1, xmax - xmin)
    height = max(1, ymax - ymin)
    target = int(canvas_size * 0.86)
    scale = target / max(width, height)
    offset_x = int((canvas_size - width * scale) / 2)
    offset_y = int((canvas_size - height * scale) / 2)

    def map_point(x: int, y: int) -> tuple[int, int]:
        nx = int((x - xmin) * scale + offset_x)
        ny = int((y - ymin) * scale + offset_y)
        return max(0, min(canvas_size - 1, nx)), max(0, min(canvas_size - 1, ny))

    prev: tuple[int, int] | None = None
    radius = max(1, thickness // 2)
    for x, y, pen in points:
        if pen == 0:
            prev = None
            continue
        current = map_point(x, y)
        if prev is not None:
            cv2.line(img, prev, current, 255, thickness, cv2.LINE_AA)
        else:
            cv2.circle(img, current, radius, 255, -1, cv2.LINE_AA)
        prev = current
    return img


def gaussian_soft_blur(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image.astype(np.float32), (3, 3), sigmaX=0.5)


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def save_hanzi_debug(runtime_dir: Path, raw: np.ndarray, blurred: np.ndarray) -> dict[str, str]:
    stamp = str(int(time.time() * 1000))
    raw_path = runtime_dir / "latest_render.png"
    input_path = runtime_dir / "latest_input_128.png"
    write_image(raw_path, raw)
    write_image(input_path, np.clip(blurred, 0, 255).astype(np.uint8))
    return {
        "raw": f"/api/debug/latest_render.png?t={stamp}",
        "input_128": f"/api/debug/latest_input_128.png?t={stamp}",
    }


def image_floats_to_uint8(data: list[float]) -> np.ndarray:
    array = np.asarray(data, dtype=np.float32).reshape(28, 28)
    array = np.clip(array, 0.0, 1.0)
    return np.round((1.0 - array) * 255.0).astype(np.uint8)


def save_digit_debug(runtime_dir: Path, data: list[float]) -> str:
    stamp = str(int(time.time() * 1000))
    path = runtime_dir / "latest_digit_28.png"
    write_image(path, image_floats_to_uint8(data))
    return f"/api/debug/latest_digit_28.png?t={stamp}"
