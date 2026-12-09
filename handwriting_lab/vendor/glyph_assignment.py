"""把同一画板的原始笔段分配给字框，保留可审计的弧长区间。"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AssignmentSettings:
    temporal: float = .05
    switch: float = .10
    split: float = .07
    ambiguity: float = .035
    recognition: float = .05
    cut_policy: str = "base"


@dataclass(frozen=True)
class Span:
    stroke: int
    start: float
    end: float
    owner: int
    neighbor: int = -1


@dataclass
class Assignment:
    cost: float
    spans: tuple
    glyphs: list
    ambiguous: bool = False

    @property
    def cuts(self):
        return [span for span in self.spans if span.neighbor >= 0]

    @property
    def empty_boxes(self):
        return [i for i, glyph in enumerate(self.glyphs) if not glyph]


def arc_positions(points):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def interpolate(points, arc, positions):
    return np.column_stack([np.interp(positions, arc, points[:, axis]) for axis in (0, 1)])


def prepare_strokes(strokes, shape):
    height, width = shape[:2]
    if min(height, width) < 2 or any(not stroke for stroke in strokes):
        raise ValueError("画布尺寸必须至少为 2×2，每一笔必须含有采集点。")
    return [np.asarray([(p["x"] * (width - 1), p["y"] * (height - 1)) for p in stroke], dtype=float)
            for stroke in strokes]


def arc_grid(points, arc, *, fine=False):
    length = arc[-1]
    if length == 0:
        return np.array([0., 0.]), points[:1], points[:1]
    spacing, limit = (2.0, 145) if fine else (3.0, 97)
    edges = np.linspace(0, length, min(limit, max(2, int(np.ceil(length / spacing)) + 1)))
    return edges, interpolate(points, arc, edges), interpolate(points, arc, (edges[1:] + edges[:-1]) / 2)


def geometry(points, boxes):
    lo, hi = boxes[:, :2], boxes[:, 2:]
    centres = (lo + hi) / 2
    size = np.maximum(hi - lo, 12.)
    dx = np.maximum(np.maximum(lo - points[:, None], points[:, None] - hi), 0.)
    outside = np.linalg.norm(dx / size, axis=2)
    offset = (points[:, None] - centres) / size
    cost = 2.8 * np.minimum(outside, 1.5) + .55 * np.minimum((offset**2).sum(axis=2), 2.)
    return cost, outside


def temporal_cost(features, boxes, settings):
    count, letters = len(features), len(boxes)
    anchors = [[] for _ in boxes]
    for i, (_, _, values, outside) in enumerate(features):
        costs = values.mean(axis=0)
        order = np.argsort(costs)
        first, second = order[:2]
        if costs[second] - costs[first] >= .17 and np.mean(outside[:, first] <= .01) >= .8:
            anchors[first].append(i)
    # 与空间证据冲突时只给有限惩罚，允许补写先前的字。
    timings = np.array([np.median(a) if a else (j + .5) * count / letters - .5
                        for j, a in enumerate(anchors)])
    scale = max(2., count / letters)
    return settings.temporal * np.minimum(np.abs(np.arange(count)[:, None] - timings) / scale, 1.5)


def bridge_scores(edges, vertices, values, boxes, a, b, height, step, settings):
    """同时枚举连接段的两个边界，允许切口落在原笔段内部。"""
    count = len(edges)
    interval = edges[None, :] - edges[:, None]
    centre = (boxes[:, 0] + boxes[:, 2]) / 2
    direction = 1 if b > a else -1
    dx = direction * (vertices[None, :, 0] - vertices[:, None, 0])
    chord = np.linalg.norm(vertices[None] - vertices[:, None], axis=2)
    midpoint = (vertices[None, :, 0] + vertices[:, None, 0]) / 2
    seam = (centre[a] + centre[b]) / 2
    gap = max(0., max(boxes[a, 0], boxes[b, 0]) - min(boxes[a, 2], boxes[b, 2]))
    max_bridge = min(128., max(24., .94 * height, gap + 24.))
    window = max(2, round(min(20., .26 * height) / step))
    before = np.maximum(0, np.arange(count) - window)
    after = np.minimum(count - 1, np.arange(count) + window)
    contrast = np.r_[0., np.cumsum(values[:, b] - values[:, a])]
    left = (contrast - contrast[before]) / np.maximum(1, np.arange(count) - before)
    right = (contrast - contrast[after]) / np.maximum(1, after - np.arange(count))
    phase = min(6., .12 * height)
    prefix = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
    left_support = (prefix[:, a] - prefix[before, a]) / np.maximum(1, np.arange(count) - before)
    right_support = (prefix[after, b] - prefix[:, b]) / np.maximum(1, after - np.arange(count))
    valid = ((interval >= -1e-8) & (interval <= max_bridge)
             & (edges[:, None] >= phase) & ((edges[-1] - edges[None, :]) >= phase)
             & (left[:, None] > -.13) & (right[None, :] > -.13)
             & ((left[:, None] + right[None, :]) > .14)
             & (left_support[:, None] < .85) & (right_support[None, :] < .85)
             & (np.abs(midpoint - seam) <= max(13., .44 * height))
             & ((interval < step * .5) | ((dx > .6) & (chord >= .64 * interval))))
    before_xy = vertices - vertices[np.maximum(0, np.arange(count) - 1)]
    after_xy = vertices[np.minimum(count - 1, np.arange(count) + 1)] - vertices
    turn = 1 - (before_xy * after_xy).sum(axis=1) / np.maximum(
        1e-6, np.linalg.norm(before_xy, axis=1) * np.linalg.norm(after_xy, axis=1))
    split, turn_weight, length_weight = settings.split, .018, .18
    if settings.cut_policy in ("smooth", "strict"):
        strict = settings.cut_policy == "strict"
        valid &= ((interval >= max(3., (.085 if strict else .045) * height))
                  & (dx >= max(2., .12 * step)) & (chord >= (.93 if strict else .86) * interval))
        split += settings.switch * (.8 if strict else .45)
        turn_weight, length_weight = .042, .09
    if settings.cut_policy == "anchored":
        strict = ((interval >= max(3., .085 * height))
                  & (dx >= max(2., .12 * step)) & (chord >= .93 * interval))
        window = max(2, round(min(64., .90 * height) / step))
        starts = np.maximum(0, np.arange(count) - window)
        ends = np.minimum(count - 1, np.arange(count) + window)
        margin = values[:, b] - values[:, a]
        prior_a = np.r_[0, np.cumsum(margin >= .19)]
        prior_b = np.r_[0, np.cumsum(margin <= -.19)]
        a_evidence = step * (prior_a - prior_a[starts])
        b_evidence = step * (prior_b[ends] - prior_b)
        overlap = max(0., min(boxes[a, 2], boxes[b, 2]) - max(boxes[a, 0], boxes[b, 0]))
        rescue = ((interval >= max(2., .035 * height)) & (interval <= .54 * height)
                  & (chord >= .87 * interval) & (dx >= -min(.5 * overlap, .16 * height))
                  & (a_evidence[:, None] >= max(5., .20 * height))
                  & (b_evidence[None, :] >= max(5., .20 * height))
                  & (edges[:, None] >= phase) & ((edges[-1] - edges[None, :]) >= phase)
                  & (left_support[:, None] < .75) & (right_support[None, :] < .75)
                  & (np.abs(midpoint - seam) <= max(10., .39 * height)))
        accepted = valid & strict
        expected = max(6., min(max_bridge, gap + .22 * height))
        length_error = np.minimum(1., np.abs(interval - expected) / expected)
        penalty = (settings.split + .72 * settings.switch + (.07 if direction < 0 else 0.)
                   + .065 * np.abs(midpoint - seam) / height + .040 * interval / max(1., edges[-1])
                   - .043 * np.minimum(1., turn[:, None] + turn[None, :]) + .03 * length_error
                   + np.where(accepted, 0., .024))
        return np.where(accepted | rescue, penalty, np.inf)
    if settings.cut_policy == "adaptive":
        overlap = max(0., min(boxes[a, 2], boxes[b, 2]) - max(boxes[a, 0], boxes[b, 0]))
        reverse = min(.65 * overlap, .23 * height)
        minimum = max(1.5, .025 * height)
        valid = ((interval >= minimum) & (interval <= max_bridge)
                 & (edges[:, None] >= phase) & ((edges[-1] - edges[None, :]) >= phase)
                 & (left[:, None] > -.22) & (right[None, :] > -.22)
                 & ((left[:, None] + right[None, :]) > .15)
                 & (left_support[:, None] < .8) & (right_support[None, :] < .8)
                 & (np.abs(midpoint - seam) <= max(13., .48 * height))
                 & (dx >= 1. - reverse) & (chord >= .88 * interval))
        # 连接段应局部平顺，且两端与字内原笔画有可观测的方向变化。
        anchor = max(2, round(5. / step))
        lead = vertices - vertices[np.maximum(0, np.arange(count) - anchor)]
        tail = vertices[np.minimum(count - 1, np.arange(count) + anchor)] - vertices
        delta = vertices[None] - vertices[:, None]
        direction_xy = delta / np.maximum(chord[..., None], 1e-6)
        lead /= np.maximum(np.linalg.norm(lead, axis=1)[:, None], 1e-6)
        tail /= np.maximum(np.linalg.norm(tail, axis=1)[:, None], 1e-6)
        contrast_before = np.clip(1. - (direction_xy * lead[:, None]).sum(axis=2), 0., 1.)
        contrast_after = np.clip(1. - (direction_xy * tail[None, :]).sum(axis=2), 0., 1.)
        shoulder = .65 * np.minimum(contrast_before, contrast_after) + .35 * np.maximum(contrast_before, contrast_after)
        # 小间距允许短而偏竖的切口，间距大时按字框距离提高长度预期。
        expected = min(max_bridge, max(6., gap + .22 * height))
        length_error = np.minimum(1., np.abs(interval - expected) / max(expected, 1.))
        penalty = (settings.split + (.07 if direction < 0 else 0.)
                   + .055 * np.abs(midpoint - seam) / max(1., height)
                   + .052 * length_error - .105 * shoulder)
        return np.where(valid, penalty, np.inf)
    penalty = (split + (.07 if direction < 0 else 0.)
               + .06 * np.abs(midpoint - seam) / max(1., height)
               - turn_weight * np.minimum(1., turn[:, None] + turn[None, :]))
    return np.where(valid, penalty + length_weight * interval / max(1., edges[-1]), np.inf)


def stroke_choices(feature, boxes, prior, height, settings, stroke_id, learned=None):
    edges, vertices, spatial, _ = feature
    length = edges[-1]
    values = spatial + prior
    if length == 0:
        return [(float(cost), (Span(stroke_id, 0., 0., j),)) for j, cost in enumerate(values[0])]
    step = length / (len(edges) - 1)
    weights = np.diff(edges) / length if learned is not None else step / length
    prefix = np.vstack([np.zeros(len(boxes)), np.cumsum(values * np.broadcast_to(weights, (len(values),))[:, None],
                                                       axis=0)]).T
    options = [(float(cost), (Span(stroke_id, 0., length, j),)) for j, cost in enumerate(prefix[:, -1])]
    if (learned is not None and not learned) or (learned is None and (
            settings.cut_policy == "whole" or length < max(10., .19 * height)
            or np.ptp(vertices[:, 0]) < max(8., .16 * height))):
        return options

    for direction in (1, -1):
        dp = prefix.copy()
        previous = {}
        order = range(len(boxes) - 1) if direction == 1 else range(len(boxes) - 1, 0, -1)
        cells = max(1, int(np.ceil(min(6., .12 * height) / step)))
        indices = np.arange(len(edges))
        for a in order:
            b = a + direction
            if learned is None:
                seam = (boxes[a, 0] + boxes[a, 2] + boxes[b, 0] + boxes[b, 2]) / 4
                if not vertices[:, 0].min() - .17 * height <= seam <= vertices[:, 0].max() + .17 * height:
                    continue
                penalties = bridge_scores(edges, vertices, spatial, boxes, a, b, height, step, settings)
                last = indices - cells
            else:
                proposals = [(lo, hi, score) for source, target, lo, hi, score in learned if (source, target) == (a, b)]
                if not proposals:
                    continue
                penalties = np.full((len(edges), len(edges)), np.inf)
                for lo, hi, score in proposals:
                    i, j = np.searchsorted(edges, [lo, hi])
                    penalties[i, j] = min(penalties[i, j], settings.split - .28 * score)
                last = np.searchsorted(edges, edges - min(4., .08 * height), side="right") - 1
            transitions = dp[a, :, None] + penalties
            cut_start = transitions.argmin(axis=0)
            cost_at_end = transitions[cut_start, indices] - prefix[b]
            minimum = np.minimum.accumulate(cost_at_end)
            cut_end = np.maximum.accumulate(np.where(np.isfinite(cost_at_end) & (cost_at_end == minimum), indices, 0))
            valid_last = last >= 0
            last = np.maximum(0, last)
            improved = valid_last & (prefix[b] + minimum[last] < dp[b])
            if not np.any(improved):
                continue
            dp[b, improved] = (prefix[b] + minimum[last])[improved]
            previous[b] = (a, improved, cut_start, cut_end[last])
        for end in previous:
            if not previous[end][1][-1]:
                continue
            path = []
            j, pos = end, len(edges) - 1
            while j in previous and previous[j][1][pos]:
                a, _, start_indices, end_indices = previous[j]
                right = int(end_indices[pos])
                left = int(start_indices[right])
                path.extend((Span(stroke_id, float(edges[right]), float(edges[pos]), j),
                             Span(stroke_id, float(edges[left]), float(edges[right]), a, j)))
                j, pos = a, left
            path.append(Span(stroke_id, 0., float(edges[pos]), j))
            options.append((float(dp[end, -1]), tuple(reversed(path))))
    return options


def assemble(spans, points, arcs, boxes, shape):
    scale = max(shape[0] - 1, shape[1] - 1)
    glyphs = [[] for _ in boxes]
    for span in spans:
        if span.neighbor >= 0:
            continue
        xy, arc = points[span.stroke], arcs[span.stroke]
        if span.start == 0. and span.end == arc[-1]:
            part = xy
        else:
            first, last = interpolate(xy, arc, [span.start, span.end])
            part = np.vstack((first, xy[(arc > span.start) & (arc < span.end)], last))
        glyphs[span.owner].append([{"x": float(x / scale), "y": float(y / scale)} for x, y in part])
    return glyphs


def line_beam(choices, weights, letters, settings):
    beam = [(0., -1, 0, ())]
    for weight, options in zip(weights, choices, strict=True):
        next_beam = []
        best_cost = min(cost for cost, _ in options)
        for cost, path in options:
            if cost > best_cost + 1.1:
                continue
            first, last = path[0].owner, path[-1].owner
            visits = sum(1 << owner for owner in {span.owner for span in path if span.neighbor < 0})
            for base, previous, covered, spans in beam:
                change = first - previous
                if previous < 0:
                    jump = .65 * first
                elif change > 0:
                    jump = settings.switch + .37 * (change - 1)
                elif change < 0:
                    jump = settings.switch * (1.5 if weight < .3 else 3.) + .12 * (-change - 1)
                else:
                    jump = 0.
                next_beam.append((base + weight * cost + jump, last, covered | visits, spans + path))
        next_beam.sort(key=lambda x: x[0] - .22 * x[2].bit_count())
        beam, counts = [], {}
        for item in next_beam:
            key = (item[1], item[2])
            if counts.get(key, 0) < 3:
                beam.append(item)
                counts[key] = counts.get(key, 0) + 1
            if len(beam) == 22:
                break
    best = sorted(beam, key=lambda x: x[0] + 1.45 * (letters - x[2].bit_count()))
    return [((cost + 1.45 * (letters - covered.bit_count())) / max(1., sum(weights)), spans)
            for cost, _, covered, spans in best[:3]]


def separate_glyphs(strokes, boxes, image_shape, settings=AssignmentSettings(), *, learned=None):
    """返回至多三个候选，输入字框应按从左到右排列。候选一是几何最优。"""
    points = prepare_strokes(strokes, image_shape)
    arcs = [arc_positions(xy) for xy in points]
    if not len(boxes) or not points:
        return [Assignment(0., (), [[] for _ in boxes])]
    boxes = np.asarray(boxes, dtype=float)[:, :4]
    if not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
        raise ValueError("字框必须包含有限的正宽度和正高度。")
    if len(boxes) == 1:
        spans = tuple(Span(i, 0., float(arc[-1]), 0) for i, arc in enumerate(arcs))
        return [Assignment(0., spans, assemble(spans, points, arcs, boxes, image_shape))]
    height = float(np.median(boxes[:, 3] - boxes[:, 1]))
    features = []
    for i, (xy, arc) in enumerate(zip(points, arcs, strict=True)):
        edges, vertices, centres = arc_grid(xy, arc, fine=settings.cut_policy in ("adaptive", "anchored"))
        if learned is not None and learned.get(i):
            extra = [pos for _, _, start, end, _ in learned[i] for pos in (start, end)]
            if not all(0. < pos < arc[-1] for pos in extra):
                raise ValueError("预测切点须位于原笔画内。")
            edges = np.unique(np.r_[edges, extra])
            vertices = interpolate(xy, arc, edges)
            centres = interpolate(xy, arc, (edges[1:] + edges[:-1]) / 2)
        costs, outside = geometry(centres, boxes)
        features.append((edges, vertices, costs, outside))
    priors = temporal_cost(features, boxes, settings)
    choices = [stroke_choices(feature, boxes, priors[i], height, settings, i,
                              None if learned is None else learned.get(i, []))
               for i, feature in enumerate(features)]
    weights = [float(np.clip(arc[-1] / max(1., .45 * height), .24, 1.)) for arc in arcs]
    best = line_beam(choices, weights, len(boxes), settings)
    close = [(cost, spans) for cost, spans in best if cost - best[0][0] <= settings.ambiguity]
    return [Assignment(cost, spans, assemble(spans, points, arcs, boxes, image_shape), len(close) > 1)
            for cost, spans in close]


def choose_recognition(candidates, scores, settings):
    """scores 只含各候选中受影响字的 Top-1 对数概率。"""
    if len(candidates) <= 1 or not scores:
        return 0
    costs = [candidate.cost - settings.recognition * np.clip(score, -4., 0.)
             for candidate, score in zip(candidates, scores, strict=True)]
    best = int(np.argmin(costs))
    return best if costs[0] - costs[best] >= .006 else 0
