"""形状不变的 CASIA 密度增强。坐标已在数据集生成时归一化。"""
import numpy as np

MAX_POINTS = 768
SEED = 42
BUCKETS = (128, 256, 512, MAX_POINTS)
BATCH_SIZES = (128, 64, 24, 12)


def choose_views(lengths, rng):
    """0=原始，1=均匀新增点，2=同一笔内快慢不均。"""
    profiles = rng.choice(3, size=len(lengths), p=(.4, .3, .3))
    bands = rng.choice(4, size=len(lengths), p=(.25, .35, .25, .15))
    lo = np.array([1.25, 2, 4, 1.])[bands]
    hi = np.array([2, 4, 8, 1.])[bands]
    targets = np.rint(lengths * rng.uniform(lo, hi)).astype(int)
    long = bands == 3
    targets[long] = rng.integers(512, MAX_POINTS + 1, size=int(long.sum()))
    targets = np.clip(targets, lengths, MAX_POINTS)
    return profiles, np.where(profiles == 0, lengths, targets)


def insert_points(xy, flags, target, profile, rng):
    """每条原线段只做线性插值，原始顶点和起止标记保留。"""
    if target <= len(xy):
        return xy, flags
    edges = np.diff(xy, axis=0)
    distances = np.linalg.norm(edges, axis=1).astype(np.float64)
    # 相邻两笔之间的位移用于特征，但不是可插值的笔画。
    distances[(flags[1:] & 2) != 0] = 0
    if not distances.any():
        return xy, flags
    weights = distances.copy()
    if profile == 2:
        starts = np.flatnonzero(flags & 2)
        sizes = np.diff(np.r_[starts, len(xy)])
        arc = np.r_[0., np.cumsum(distances)]
        lengths = arc[starts + sizes - 1] - arc[starts]
        origin = np.repeat(arc[starts], sizes)[:-1]
        span = np.repeat(lengths, sizes)[:-1]
        progress = (arc[:-1] + distances / 2 - origin) / np.maximum(span, 1e-12)
        ratio = rng.uniform(2., 8., len(starts))
        amplitude = np.repeat((ratio - 1) / (ratio + 1), sizes)[:-1]
        cycles = np.repeat(rng.integers(1, 3, len(starts)), sizes)[:-1]
        phase = np.repeat(rng.uniform(0., 2 * np.pi, len(starts)), sizes)[:-1]
        weights *= 1 + amplitude * np.sin(2 * np.pi * cycles * progress + phase)

    quotas = (target - len(xy)) * weights / weights.sum()
    additions = np.floor(quotas).astype(int)
    remaining = target - len(xy) - int(additions.sum())
    additions[np.argsort(additions - quotas, kind="stable")[:remaining]] += 1
    divisions = additions + 1
    anchors = np.r_[0, np.cumsum(divisions)]
    edge = np.repeat(np.arange(len(divisions)), divisions)
    ratio = (np.arange(len(edge)) - anchors[edge]) / divisions[edge]
    out = np.empty((target, 2), dtype=np.float32)
    out[:-1] = xy[edge] + ratio[:, None] * edges[edge]
    out[anchors] = xy
    marks = np.ones(target, dtype=np.uint8)
    marks[anchors] = flags
    return out, marks


def make_features(xy, flags):
    result = np.empty((len(xy), 8), dtype=np.float32)
    result[:, :2] = xy
    result[0, 2:4] = 0
    result[1:, 2:4] = np.diff(xy, axis=0)
    for i in range(3):
        result[:, 4 + i] = (flags >> i) & 1
    result[:, 7] = np.linspace(0, 1, len(xy), dtype=np.float32)
    return result
