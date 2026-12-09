"""从 CASIA 单字点迹生成符合网页画布比例的横排字框数据。"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from synthesize_yolo_data import boxes_to_yolo

PC = Path(__file__).resolve().parent
WIDTH, HEIGHT = 640, 256
CASES = ("regular", "tight", "overlap", "connected")
SPACED_CASES = ("regular", "tight", "overlap", "connected_near", "connected_mid", "connected_far")
HARD_CASES = ("overlap_multi", "tight_separate", "connected_short", "regular", "connected_mid", "connected_far")
SEED = 20261107


def character_pool(source, split, shards, rng, per_shard, excluded=frozenset()):
    mapping = json.loads((source / "label_map.json").read_text(encoding="utf-8"))["id_to_char"]
    files = json.loads((source / f"{split}_index.json").read_text(encoding="utf-8"))["files"]
    pool = []
    for shard in sorted(shards):
        with np.load(source / split / files[shard]) as data:
            xy, flags, lengths, labels = (data[key] for key in ("xy", "flags", "lengths", "labels"))
        available = [row for row in range(len(labels)) if (shard, row) not in excluded] if excluded else len(labels)
        count = available if isinstance(available, int) else len(available)
        for row in rng.choice(available, min(count, per_shard), replace=False):
            char = mapping[int(labels[row])]
            length = int(lengths[row])
            if not (len(char) == 1 and 0x3400 <= ord(char) <= 0x9fff and 5 <= length <= 550):
                continue
            points = xy[row, :length].astype(np.float32)
            span = float(np.ptp(points, axis=0).max())
            if span < 512:
                continue
            points = (points - points.min(axis=0)) / span
            starts = np.flatnonzero(flags[row, :length] & 2)
            if len(starts) == 0 or starts[0] != 0:
                continue
            pool.append((np.split(points, starts[1:]), char, (int(shard), int(row))))
    if not pool:
        raise ValueError(f"{split} 找不到合格的中文笔迹。")
    return pool


def bounds(strokes):
    points = np.concatenate(strokes)
    return points.min(axis=0), points.max(axis=0)


def curve(left, right, rng, low, high):
    """按原笔画方向生成短的平滑过渡，限制在相邻字形包络内。"""
    start, end = left[-1], right[0]
    delta = end - start
    dist = float(np.linalg.norm(delta))
    if dist < .01:
        return np.empty((0, 2), dtype=np.float32)
    outgoing = start - left[max(0, len(left) - 3)]
    incoming = right[min(2, len(right) - 1)] - end
    base = delta / dist
    directions = [(base + .45 * vector / max(1e-4, np.linalg.norm(vector)))
                  for vector in (outgoing, incoming)]
    p1 = start + directions[0] * dist * rng.uniform(.18, .33)
    p2 = end - directions[1] * dist * rng.uniform(.18, .33)
    t = np.linspace(0, 1, max(3, int(dist / 2) + 2), dtype=np.float32)[1:-1, None]
    q = 1 - t
    return np.clip(q**3 * start + 3*q*q*t*p1 + 3*q*t*t*p2 + t**3*end, low, high)


def join_inner(strokes, rng):
    low, high = bounds(strokes)
    max_distance = .25 * float((high - low).max())
    result = [strokes[0]]
    for stroke in strokes[1:]:
        previous = result[-1]
        if np.linalg.norm(previous[-1] - stroke[0]) < max_distance and rng.random() < .45:
            result[-1] = np.concatenate((previous, curve(previous, stroke, rng, low, high), stroke))
        else:
            result.append(stroke)
    return result


def paint(canvas, strokes, thickness, offset=(0, 0)):
    for stroke in strokes:
        points = np.rint(stroke).astype(np.int32) - np.asarray(offset, dtype=np.int32)
        if len(points) == 1:
            cv2.circle(canvas, tuple(points[0]), 1, 255, -1, cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [points], False, 255, thickness, cv2.LINE_AA)


def glyph_contacts(glyphs, boxes, thickness):
    """测量各字真实墨迹之间的水平空隙和相交次数，忽略抗锯齿的微弱边缘。"""
    parts = []
    for glyph, (x1, y1, x2, y2) in zip(glyphs, boxes, strict=True):
        canvas = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        paint(canvas, glyph, thickness, (x1, y1))
        ink = canvas > 32
        columns = np.flatnonzero(ink.any(axis=0)) + x1
        parts.append((ink, (x1, y1, x2, y2), (int(columns[0]), int(columns[-1]))))
    gaps, contacts = [], 0
    for (a, (x1, y1, x2, y2), (_, right)), (b, (x3, y3, x4, y4), (left, _)) in zip(parts, parts[1:]):
        gaps.append(left - right - 1)
        lo, hi = (max(x1, x3), max(y1, y3)), (min(x2, x4), min(y2, y4))
        if lo[0] < hi[0] and lo[1] < hi[1]:
            shared = a[lo[1] - y1:hi[1] - y1, lo[0] - x1:hi[0] - x1] & b[lo[1] - y3:hi[1] - y3, lo[0] - x3:hi[0] - x3]
            contacts += bool(shared.any())
    return gaps, contacts


def make_line(pool, case, rng, *, training, include_glyphs=False, include_truth=False):
    connected = case.startswith("connected")
    count = int(rng.integers(2, 7))
    if case == "regular" and rng.random() < .24:
        count = 1
    elif case != "regular" and rng.random() < .4:
        count = 2
    if case == "overlap_multi":
        count = int(rng.integers(3, 7))
    base = float(rng.uniform(45, 143))
    thickness = int(rng.choice((2, 3, 4), p=(.18, .65, .17))) if training else 3
    glyphs, chars, sources = [], [], []
    right, last_width = 0., base
    for i in range(count):
        strokes, char, source = pool[int(rng.integers(len(pool)))]
        angle = math.radians(float(rng.uniform(-9, 9)))
        cos, sin = math.cos(angle), math.sin(angle)
        transform = np.array(((cos, -sin + rng.uniform(-.12, .12)), (sin, cos)), dtype=np.float32)
        scale = base * rng.uniform(.74, 1.18) * np.array((rng.uniform(.8, 1.18), 1.))
        strokes = [(stroke @ transform.T * scale).astype(np.float32) for stroke in strokes]
        low, high = bounds(strokes)
        width, height = high - low
        if i == 0:
            gap = 0.
        elif case == "regular":
            gap = rng.uniform(.13, .42) * base
        elif case == "tight":
            gap = rng.uniform(6., 11.)
        elif case == "overlap":
            gap = -rng.uniform(.10, .25) * min(width, last_width)
        elif case == "overlap_multi":
            gap = -rng.uniform(.15, .37) * min(width, last_width)
        elif case == "tight_separate":
            gap = thickness + rng.uniform(2.5, 5.5)
        elif case == "connected_mid":
            gap = rng.uniform(.09, .21) * base
        elif case == "connected_far":
            gap = rng.uniform(.25, .45) * base
        elif case in ("connected_near", "connected_short"):
            gap = rng.uniform(-.14, .075) * min(width, last_width)
        else:
            gap = rng.uniform(-.14, .16) * min(width, last_width)
        left = right + gap
        offset = np.array((left, rng.uniform(-.21, .21) * base - height * .5), dtype=np.float32) - low
        strokes = [stroke + offset for stroke in strokes]
        if connected:
            strokes = join_inner(strokes, rng)
        glyphs.append(strokes)
        chars.append(char)
        sources.append(source)
        right, last_width = left + width, width

    lo, hi = bounds([stroke for glyph in glyphs for stroke in glyph])
    span = np.maximum(hi - lo, 1.)
    fit = min(1., (WIDTH - 40) / span[0], (HEIGHT - 46) / span[1])
    offset = np.array((rng.uniform(12, WIDTH - span[0] * fit - 12),
                       rng.uniform(15, HEIGHT - span[1] * fit - 15)), dtype=np.float32)
    glyphs = [[(stroke - lo) * fit + offset for stroke in glyph] for glyph in glyphs]
    envelopes = [bounds(glyph) for glyph in glyphs]
    pad = max(1, thickness // 2 + 1)
    boxes = [(int(math.floor(low[0])) - pad, int(math.floor(low[1])) - pad,
              int(math.ceil(high[0])) + pad + 1, int(math.ceil(high[1])) + pad + 1)
             for low, high in envelopes]
    ink_gaps, ink_contacts = [], None
    if case in ("overlap_multi", "tight_separate"):
        ink_gaps, ink_contacts = glyph_contacts(glyphs, boxes, thickness)
        if case == "tight_separate" and (ink_contacts or any(not 1 <= gap <= 5 for gap in ink_gaps)):
            return None
        if case == "overlap_multi" and (ink_contacts < 2 or any(gap >= 0 for gap in ink_gaps)):
            return None
    strokes = list(glyphs[0])
    truth = [[(0, len(stroke) - 1, 0, -1)] for stroke in strokes] if include_truth else None
    linked = set()
    if connected:
        distances = [np.linalg.norm(a[-1][-1] - b[0][0]) for a, b in zip(glyphs, glyphs[1:])]
        eligible = [i for i, dist in enumerate(distances) if 2 <= dist <= min(40., .52 * base * fit)
                    ] if case == "connected_short" else list(range(len(distances)))
        if not eligible or (case != "connected" and min(distances[i] for i in eligible) > 1.45 * base * fit):
            return None
        linked = {min(eligible, key=distances.__getitem__)}
        linked.update(i for i in eligible if distances[i] < base * fit and rng.random() < .45)
    bridge_lengths = []
    for i, glyph in enumerate(glyphs[1:]):
        if i in linked:
            a, b = envelopes[i], envelopes[i + 1]
            bridge = curve(strokes[-1], glyph[0], rng, np.minimum(a[0], b[0]), np.maximum(a[1], b[1]))
            path = np.concatenate((strokes[-1][-1:], bridge, glyph[0][:1]))
            length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            if case == "connected_short" and length > 45:
                return None
            bridge_lengths.append(round(length, 2))
            if truth is not None:
                start = len(strokes[-1]) - 1
                end = start + len(bridge) + 1
                truth[-1].extend(((start, end, i, i + 1), (end, end + len(glyph[0]) - 1, i + 1, -1)))
                truth.extend([(0, len(stroke) - 1, i + 1, -1)] for stroke in glyph[1:])
            strokes[-1] = np.concatenate((strokes[-1], bridge, glyph[0]))
            strokes.extend(glyph[1:])
        else:
            strokes.extend(glyph)
            if truth is not None:
                truth.extend([(0, len(stroke) - 1, i + 1, -1)] for stroke in glyph)

    canvas = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    paint(canvas, strokes, thickness)
    if training and rng.random() < .10:
        canvas = cv2.GaussianBlur(canvas, (3, 3), .45)
    labels = boxes_to_yolo(boxes, WIDTH, HEIGHT)
    if len(labels) != count:
        raise ValueError("合成字框超出画布。")
    info = {"case": case, "boxes": boxes, "text": "".join(chars), "source": sources,
            "bridges": len(linked), "ink_gaps_px": ink_gaps, "ink_contacts": ink_contacts,
            "bridge_lengths_px": bridge_lengths, "linked_gaps_px": [
                round(float(envelopes[i + 1][0][0] - envelopes[i][1][0]), 2) for i in sorted(linked)]}
    if include_glyphs:
        info["glyph_strokes"] = glyphs
    if include_truth:
        info["stroke_truth"] = truth
    return canvas, labels, info, strokes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PC / "olhwdb_seq_768")
    parser.add_argument("--output", type=Path, default=PC / "yolo_hanzi_dense_dataset")
    parser.add_argument("--train-count", type=int, default=18000)
    parser.add_argument("--val-count", type=int, default=1600)
    parser.add_argument("--test-count", type=int, default=2000)
    parser.add_argument("--spacing-bands", action="store_true", help="连笔分别生成近、中、远距离")
    parser.add_argument("--hard-ablation", action="store_true", help="生成困难样本扩量对照数据")
    parser.add_argument("--exclude-evaluation", type=Path, action="append", default=[])
    args = parser.parse_args()
    if min(args.train_count, args.val_count, args.test_count) < 4:
        parser.error("每个分区至少需要四张图。")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "dataset_manifest.json"
    settings = {"source": str(args.source.resolve()), "seed": SEED, "canvas": [WIDTH, HEIGHT],
                "counts": {"train": args.train_count, "val": args.val_count, "test": args.test_count}}
    cases = HARD_CASES if args.hard_ablation else SPACED_CASES if args.spacing_bands else CASES
    if args.spacing_bands:
        settings["cases"] = list(cases)
    if args.hard_ablation:
        settings.update(cases=list(cases), exclude_evaluation=[str(path.resolve()) for path in args.exclude_evaluation])
        if args.train_count % 60 or args.val_count % 9 or args.test_count % 9:
            parser.error("扩量对照要求训练张数为 60 的倍数，验证和测试张数为 9 的倍数。")
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8"))["settings"] != settings:
            raise ValueError("输出目录已包含另一套数据，使用新目录。")
        print(f"数据集已生成：{args.output}", flush=True)
        return
    cv2.setNumThreads(1)
    seed = np.random.default_rng(SEED)
    sizes = {split: len(json.loads((args.source / f"{split}_index.json").read_text())["files"])
             for split in ("train", "test")}
    test_shards = seed.permutation(sizes["test"])
    groups = {"train": seed.choice(sizes["train"], sizes["train"] if args.hard_ablation else min(125, sizes["train"]), replace=False).tolist(),
              "val": test_shards[:len(test_shards)//2].tolist(),
              "test": test_shards[len(test_shards)//2:].tolist()}
    excluded = set()
    for directory in args.exclude_evaluation:
        for split in ("val", "test"):
            with (directory / f"{split}.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    excluded.update(map(tuple, json.loads(line)["source"]))
    for part, (subset, count) in enumerate(settings["counts"].items()):
        rng = np.random.default_rng([SEED, part, 3] if args.hard_ablation else [SEED, part])
        source_split = "train" if subset == "train" else "test"
        per_shard = (420 if args.hard_ablation else 360) if part == 0 else 240
        pool = character_pool(args.source, source_split, groups[subset], rng, per_shard,
                              excluded=excluded if part else frozenset())
        print(f"{subset}: {len(pool)} 条来源笔迹，合成 {count} 张图", flush=True)
        images, labels = [args.output / kind / subset for kind in ("images", "labels")]
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        if args.hard_ablation:
            weights = (24, 15, 15, 2, 2, 2) if part == 0 else (2, 2, 2, 1, 1, 1)
            plan = np.repeat(cases, [count * weight // sum(weights) for weight in weights])
            rng.shuffle(plan)
        with (args.output / f"{subset}.jsonl").open("w", encoding="utf-8") as stream:
            for i in range(count):
                case = str(plan[i]) if args.hard_ablation else cases[i % len(cases)]
                for _ in range(100 if args.hard_ablation else 40):
                    generated = make_line(pool, case, rng, training=part == 0)
                    if generated is not None:
                        break
                if generated is None:
                    raise ValueError(f"无法生成长度合理的连笔样本 {i}。")
                image, boxes, info, strokes = generated
                name = f"{i:06d}"
                ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    raise OSError(f"无法写入 {name}.png")
                png.tofile(images / f"{name}.png")
                (labels / f"{name}.txt").write_text("\n".join(boxes) + "\n", encoding="ascii")
                if subset == "test":
                    info["strokes"] = [np.round(stroke, 3).tolist() for stroke in strokes]
                stream.write(json.dumps({"name": name, **info}, ensure_ascii=False) + "\n")
                if (i + 1) % 2000 == 0:
                    print(f"{subset}: {i + 1}/{count}", flush=True)
    (args.output / "data.yaml").write_text(
        f"path: {json.dumps(args.output.resolve().as_posix(), ensure_ascii=False)}\n"
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: hanzi\n", encoding="utf-8")
    manifest.write_text(json.dumps({"settings": settings, "source_shards": groups}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
