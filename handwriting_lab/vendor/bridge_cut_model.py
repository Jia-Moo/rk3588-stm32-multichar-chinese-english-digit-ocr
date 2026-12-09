"""小型时序网络，预测相邻字框之间的跨字连接与弧长端点。"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .glyph_assignment import arc_positions, interpolate

STEPS = 112
SPACING = 1.8
CHANNELS = 24


@dataclass
class Window:
    stroke: int
    a: int
    b: int
    arc: np.ndarray
    features: np.ndarray
    height: float


class BridgeNet(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.input = nn.Conv1d(CHANNELS, width, 1)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2 * d, dilation=d, groups=width),
            nn.BatchNorm1d(width), nn.SiLU(), nn.Conv1d(width, width, 1), nn.SiLU()
        ) for d in (1, 2, 4, 8, 16, 2))
        self.boundary = nn.Conv1d(width, 4, 1)
        self.owner = nn.Conv1d(width, 4, 1)
        self.presence = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, features, mask):
        x = self.input(features) * mask[:, None]
        for block in self.blocks:
            x = (x + block(x)) * mask[:, None]
        maximum = x.masked_fill(~mask[:, None], -1e4).amax(dim=2)
        mean = x.sum(dim=2) / mask.sum(dim=1, keepdim=True)
        presence = self.presence(torch.cat((maximum, mean), dim=1)).squeeze(1)
        boundary = self.boundary(x)
        return (presence, boundary[:, :2].masked_fill(~mask[:, None], -1e4),
                .55 * boundary[:, 2:].tanh(), self.owner(x))


def offset_outside(points, box):
    return np.maximum(np.maximum(box[:2] - points, points - box[2:]), 0.)


def unit(points):
    return points / np.maximum(1e-5, np.linalg.norm(points, axis=1, keepdims=True))


def windows_for_line(paths, boxes):
    """只使用原笔顺和字框提出待判断窗口，不读取标签。"""
    if len(boxes) < 2 or not paths:
        return
    boxes = np.asarray(boxes, dtype=float)[:, :4]
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    spans = np.maximum(boxes[:, 2:] - boxes[:, :2], 12.)
    means = np.asarray([path.mean(axis=0) for path in paths])
    for index, path in enumerate(paths):
        arc = arc_positions(path)
        length = arc[-1]
        if length < 8.:
            continue
        grid = np.linspace(0., length, min(4096, int(np.ceil(length / SPACING)) + 1))
        points = interpolate(path, arc, grid)
        ids = np.arange(len(grid))
        left = unit(points - points[np.maximum(0, ids - 2)])
        right = unit(points[np.minimum(len(grid) - 1, ids + 2)] - points)
        tangent = unit(left + right)
        turn = np.clip(1. - (left * right).sum(axis=1), 0., 2.)
        low, high = points.min(axis=0), points.max(axis=0)
        for a in range(len(boxes) - 1):
            b = a + 1
            height = float(np.mean(spans[[a, b], 1]))
            seam = (centres[a] + centres[b]) / 2
            pad = max(8., .28 * height)
            if np.any(high < boxes[[a, b], :2] - pad) or np.any(low > boxes[[a, b], 2:] + pad):
                continue
            distances = [np.linalg.norm(offset_outside(points, boxes[k]), axis=1) / height for k in (a, b)]
            # 至少有一段同时靠近两个字框，给较短和较竖的连接留出余量。
            near = np.flatnonzero((distances[0] < .40) & (distances[1] < .40))
            if not near.size:
                continue
            final_start = max(0, len(grid) - STEPS)
            starts = list(range(0, final_start + 1, 62))
            if starts[-1] != final_start:
                starts.append(final_start)
            for start in starts:
                end = min(len(grid), start + STEPS)
                if not np.any((near >= start) & (near < end)):
                    continue
                sl = slice(start, end)
                p = points[sl]
                for source, target, direction in ((a, b, 1), (b, a, -1)):
                    view = np.array([direction, 1.])
                    sa, sb = spans[source], spans[target]
                    da, db = (distances[0][sl], distances[1][sl]) if direction == 1 else (
                        distances[1][sl], distances[0][sl])
                    previous = (means[index - 1] - seam) / height * view if index else np.zeros(2)
                    following = (means[index + 1] - seam) / height * view if index + 1 < len(paths) else np.zeros(2)
                    constants = np.array([
                        min(length / height, 15.) / 5., index / max(1, len(paths) - 1),
                        (centres[target, 0] - centres[source, 0]) * direction / height,
                        (centres[target, 1] - centres[source, 1]) / height,
                        sa[0] / height, sb[0] / height, sa[1] / height, sb[1] / height,
                        previous[0], previous[1], following[0], following[1],
                    ])
                    features = np.column_stack((
                        (p - seam) / height * view, (p - centres[source]) / sa * view,
                        (p - centres[target]) / sb * view, da, db, tangent[sl] * view,
                        turn[sl], grid[sl] / length, np.broadcast_to(constants, (end - start, len(constants))),
                    ))
                    yield Window(index, source, target, grid[sl], np.clip(features, -6, 6).astype(np.float32).T, height)


def padded(windows):
    values = np.zeros((len(windows), CHANNELS, STEPS), dtype=np.float16)
    lengths = np.array([len(window.arc) for window in windows], dtype=np.uint8)
    for i, window in enumerate(windows):
        values[i, :, :lengths[i]] = window.features
    return values, lengths


def decode(window, presence, endpoints, offsets, owners):
    """联合选择一个有序且长度合理的起止区间。"""
    arc = window.arc
    size = len(arc)
    length = arc[None, :] - arc[:, None]
    owner = np.r_[0., np.cumsum(owners[:size])]
    covered = (owner[None, 1:] - owner[:-1, None]) / np.maximum(
        1, np.arange(size)[None, :] - np.arange(size)[:, None] + 1)
    score = endpoints[0, :size, None] + endpoints[1, None, :size] + .7 * covered
    valid = (length >= 1.4) & (length <= max(50., min(140., 1.4 * window.height)))
    # 需要在两端留下属于各字的原笔段。
    valid[0] = False
    valid[:, -1] = False
    if not valid.any():
        return None
    i, j = np.unravel_index(np.argmax(np.where(valid, score, -np.inf)), score.shape)
    step = arc[1] - arc[0]
    start, end = arc[i] + offsets[0, i] * step, arc[j] + offsets[1, j] * step
    if start >= end:
        start, end = arc[i], arc[j]
    return (window.a, window.b, float(start), float(end), float(presence))


@torch.inference_mode()
def predict_windows(model, windows, device, batch=128, floor=.10):
    result = []
    for start in range(0, len(windows), batch):
        group = windows[start:start + batch]
        x, lengths = padded(group)
        mask = torch.arange(STEPS, device=device)[None, :] < torch.as_tensor(lengths, device=device)[:, None]
        scores, edges, offsets, owners = model(torch.from_numpy(x).to(device, dtype=torch.float32), mask)
        probabilities = scores.sigmoid().cpu().numpy()
        edges, offsets = edges.cpu().numpy(), offsets.cpu().numpy()
        bridge = owners.softmax(dim=1)[:, 2].cpu().numpy()
        for i, (window, probability) in enumerate(zip(group, probabilities, strict=True)):
            if probability < floor:
                continue
            decoded = decode(window, probability, edges[i], offsets[i], bridge[i])
            if decoded is not None:
                result.append((start + i, window.stroke, decoded))
    return result
