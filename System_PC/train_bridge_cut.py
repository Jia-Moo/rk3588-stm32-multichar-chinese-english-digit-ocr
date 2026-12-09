"""从合成逐段标签训练跨字连笔检测与端点定位。"""
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import benchmark_glyph_assignment as bench
from vendor.bridge_cut_model import BridgeNet, STEPS, Window, decode, padded, windows_for_line
from vendor.glyph_assignment import arc_positions, prepare_strokes
from refine_glyph_cuts import fixed_boxes
from synthesize_yolo_dense import character_pool, make_line

OUT = bench.PC / "model_data_bridge_cut_v1"
DATA = bench.PC / "yolo_hanzi_dense_ablation_dataset"
DETECTOR = bench.PC / "model_data_yolo_dense_ablation/expanded/train/weights/last.pt"
SEED = 20261108
TRAIN_PLAN = {"connected_short": 10500, "connected_near": 2400, "connected_mid": 1500,
              "connected_far": 900, "overlap_multi": 4800, "tight_separate": 1800, "regular": 900}


def jitter_boxes(boxes, rng):
    values = np.asarray(boxes, dtype=float).copy()
    if rng.random() < .7:
        size = values[:, 3] - values[:, 1]
        values += np.clip(rng.normal(0., .047, values.shape), -.14, .14) * size[:, None]
        values[:, 2:] = np.maximum(values[:, 2:], values[:, :2] + 7.)
    return values


def training_lines(dataset):
    settings = json.loads((dataset / "dataset_manifest.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(SEED)
    shards = settings["source_shards"]["train"]
    pool = character_pool(Path(settings["settings"]["source"]), "train", shards, rng, 275)
    plan = np.repeat(list(TRAIN_PLAN), list(TRAIN_PLAN.values()))
    rng.shuffle(plan)
    print("source trajectories", len(pool), "shards", len(shards), flush=True)
    for case in plan:
        for _ in range(100):
            result = make_line(pool, str(case), rng, training=True, include_truth=True)
            if result is not None:
                break
        if result is None:
            raise RuntimeError(f"合成失败 {case}")
        _, _, info, strokes = result
        count = len(info["boxes"])
        boxes = jitter_boxes(info["boxes"], rng)
        paths = [np.round(path, 3).astype(float) for path in strokes]
        flip = rng.random() < .14
        if flip:
            for path in paths:
                path[:, 0] = bench.WIDTH - 1 - path[:, 0]
            boxes[:, [0, 2]] = bench.WIDTH - 1 - boxes[:, [2, 0]]
            boxes = boxes[::-1]
        truth = []
        for path, intervals in zip(paths, info["stroke_truth"], strict=True):
            arc = arc_positions(path)
            truth.append([(float(arc[lo]), float(arc[hi]), count - 1 - a if flip else a,
                           count - 1 - b if flip and b >= 0 else b) for lo, hi, a, b in intervals])
        yield paths, boxes, truth, list(range(count)), str(case)


def validation_lines(dataset):
    samples = bench.replay(dataset, "val")
    boxes = fixed_boxes(DETECTOR, samples)
    for sample, predicted in zip(samples, boxes, strict=True):
        mapping, _ = bench.detection_mapping(predicted, sample.row["boxes"])
        paths = prepare_strokes(sample.strokes, bench.SHAPE)
        truth = [[] for _ in paths]
        for s in sample.truth:
            truth[s.stroke].append((s.start, s.end, s.owner, s.neighbor))
        yield paths, predicted, truth, mapping, sample.row["case"]


def line_examples(paths, boxes, truth, mapping, rng, train):
    positives, negatives = {}, []
    reach = set()
    for window in windows_for_line(paths, boxes):
        a, b = mapping[window.a], mapping[window.b]
        step = window.arc[1] - window.arc[0]
        row = truth[window.stroke]
        correct_links = [(i, lo, hi) for i, (lo, hi, source, target) in enumerate(row)
                         if a >= 0 and b >= 0 and (source, target) == (a, b)]
        covered = [(i, lo, hi) for i, lo, hi in correct_links
                   if window.arc[1] - .5 * step <= lo <= hi <= window.arc[-2] + .5 * step]
        if covered:
            i, lo, hi = max(covered, key=lambda item: min(item[1] - window.arc[0], window.arc[-1] - item[2]))
            margin = min(lo - window.arc[0], window.arc[-1] - hi)
            key = (window.stroke, i)
            reach.add(key)
            if not train:
                positives[(window.stroke, i, window.arc[0])] = (margin, window, a, b, lo, hi)
            elif key not in positives or margin > positives[key][0]:
                positives[key] = (margin, window, a, b, lo, hi)
        elif not any(min(hi, window.arc[-1]) - max(lo, window.arc[0]) > .55 * step for _, lo, hi in correct_links):
            negatives.append((window, a, b, None, None))
    if train and len(negatives) > 5:
        negatives = [negatives[i] for i in rng.choice(len(negatives), 5, replace=False)]
    return [row[1:] for row in positives.values()] + negatives, len(reach)


def pack(examples):
    x, length = padded([item[0] for item in examples])
    targets = np.full((len(x), STEPS), -100, dtype=np.int8)
    bounds = np.full((len(x), 2), -1., dtype=np.float32)
    endpoints = np.zeros((len(x), 2), dtype=np.uint8)
    offsets = np.zeros((len(x), 2), dtype=np.float32)
    # Owner targets are added by the caller using the original per-stroke spans.
    for i, (window, a, b, lo, hi, truth) in enumerate(examples):
        owner = targets[i, :length[i]]
        owner[:] = 3
        for start, end, source, target in truth[window.stroke]:
            label = (2 if (source, target) == (a, b) else 3) if target >= 0 else (
                0 if source == a else 1 if source == b else 3)
            owner[(window.arc >= start) & (window.arc <= end)] = label
        if lo is not None:
            bounds[i] = (lo, hi)
            pos = (bounds[i] - window.arc[0]) / (window.arc[1] - window.arc[0])
            endpoints[i] = np.clip(np.rint(pos), 1, len(window.arc) - 2)
            offsets[i] = np.clip(pos - endpoints[i], -.55, .55)
    first = np.asarray([row[0].arc[0] for row in examples], dtype=np.float32)
    step = np.asarray([row[0].arc[1] - row[0].arc[0] for row in examples], dtype=np.float32)
    height = np.asarray([row[0].height for row in examples], dtype=np.float32)
    return (x, length, targets, bounds, endpoints, offsets, first, step, height)


def cache_lines(directory, split, iterator):
    datafile = directory / f"{split}_windows.npz"
    audit = directory / f"{split}_data.json"
    if datafile.exists() and audit.exists():
        return
    train = split == "train"
    rng = np.random.default_rng(SEED + 3)
    chunks, pending, stats = [], [], Counter()
    for line_index, (paths, boxes, truth, mapping, case) in enumerate(iterator, 1):
        windows, reached = line_examples(paths, boxes, truth, mapping, rng, train)
        stats["lines"] += 1
        stats[f"lines_{case}"] += 1
        stats["true_links"] += sum(b >= 0 for spans in truth for _, _, _, b in spans)
        stats["reachable_links"] += reached
        stats["positive_windows"] += sum(item[3] is not None for item in windows)
        stats["negative_windows"] += sum(item[3] is None for item in windows)
        pending.extend((*window, truth) for window in windows)
        if len(pending) >= 2000:
            chunks.append(pack(pending))
            pending.clear()
        if line_index % 3000 == 0:
            print(split, dict(stats), flush=True)
    if pending:
        chunks.append(pack(pending))
    temporary = datafile.with_suffix(".tmp.npz")
    np.savez(temporary, **{f"arr_{i}": np.concatenate(group) for i, group in enumerate(zip(*chunks, strict=True))})
    temporary.replace(datafile)
    bench.write_report(audit, dict(stats))
    print(split, dict(stats), flush=True)


def device_batch(data, indices, device):
    tensors = [torch.from_numpy(value[indices]).to(device) for value in data[:6]]
    x, lengths, owner, bounds, bins, offsets = tensors
    mask = torch.arange(STEPS, device=device)[None] < lengths[:, None]
    return x.float(), mask, owner.long(), bounds[:, 0] >= 0, bins.long(), offsets.float()


def loss_for(model, data, weights):
    x, mask, labels, positive, bins, offsets = data
    presence, boundary, residual, owner = model(x, mask)
    binary = F.binary_cross_entropy_with_logits(presence.float(), positive.float())
    points = F.cross_entropy(owner.float(), labels, weight=weights)
    if positive.any():
        heatmap = F.cross_entropy(boundary[positive].float().reshape(-1, STEPS), bins[positive].reshape(-1))
        fractional = residual[positive].gather(2, bins[positive, :, None]).squeeze(2)
        return binary + .70 * heatmap + .30 * points + .20 * F.smooth_l1_loss(fractional.float(), offsets[positive])
    return binary + .30 * points


@torch.inference_mode()
def window_validation(model, data, device):
    scores, proposals = [], []
    for ids in np.array_split(np.arange(len(data[0])), math.ceil(len(data[0]) / 256)):
        x, mask, *_ = device_batch(data, ids, device)
        presence, heatmap, offset, owner = model(x, mask)
        p = presence.sigmoid().cpu().numpy()
        heatmap, offset, owner = heatmap.cpu().numpy(), offset.cpu().numpy(), owner.softmax(1)[:, 2].cpu().numpy()
        for local, row in enumerate(ids):
            size = int(data[1][row])
            arc = data[6][row] + np.arange(size) * data[7][row]
            window = Window(0, 0, 1, arc, None, data[8][row])
            found = decode(window, p[local], heatmap[local], offset[local], owner[local]) if p[local] >= .10 else None
            truth = data[3][row]
            tolerance = max(3., .05 * window.height)
            hit = found is not None and truth[0] >= 0 and max(abs(truth[0] - found[2]), abs(truth[1] - found[3])) <= tolerance
            scores.append(bool(hit))
            proposals.append(p[local] if found is not None else -1.)
    scores, proposals = np.asarray(scores), np.asarray(proposals)
    positives = int((data[3][:, 0] >= 0).sum())
    trials = []
    for threshold in (.25, .40, .55, .70, .85):
        selected = proposals >= threshold
        tp = int((scores & selected).sum())
        trials.append((2 * tp / max(1, int(selected.sum()) + positives), threshold))
    return max(trials)


def train(directory, epochs):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BridgeNet().to(device)
    data = []
    for part in ("train", "val"):
        with np.load(directory / f"{part}_windows.npz") as cache:
            data.append(tuple(cache[f"arr_{i}"] for i in range(9)))
    train, valid = data
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0014, weight_decay=.012)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00012)
    last = directory / "last.pt"
    best = -1.
    start_epoch = 0
    if last.exists():
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        if checkpoint["epochs"] != epochs:
            raise ValueError("续训轮数与存档不一致。")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        best, start_epoch = checkpoint["best"], checkpoint["epoch"]
    weights = torch.tensor([1., 1., 2.5, .7], device=device)
    print("train windows", len(train[0]), "validation windows", len(valid[0]),
          "parameters", sum(p.numel() for p in model.parameters()), "device", device, flush=True)
    for epoch in range(start_epoch, epochs):
        model.train()
        total = 0.
        ids = np.random.default_rng([SEED, epoch]).permutation(len(train[0]))
        for step in range(0, len(ids), 192):
            indices = ids[step:step + 192]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = loss_for(model, device_batch(train, indices, device), weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f"第 {epoch + 1} 轮损失异常，保留最近存档。")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            total += loss.item() * len(indices)
        scheduler.step()
        model.eval()
        f1, threshold = window_validation(model, valid, device)
        if f1 > best:
            best = f1
            save_checkpoint(directory / "best.pt", {"model": model.state_dict(), "epoch": epoch + 1,
                                                    "window_f1": f1, "threshold": threshold})
        save_checkpoint(last, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "scheduler": scheduler.state_dict(), "epoch": epoch + 1,
                               "epochs": epochs, "best": best})
        print(f"epoch {epoch+1}/{epochs} loss={total / len(ids):.4f} validation_window_f1={f1:.4f} "
              f"threshold={threshold:.2f} best={best:.4f}", flush=True)


def save_checkpoint(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(DETECTOR.parents[3] / ".ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    torch.set_num_threads(4)
    bench.ev.cv2.setNumThreads(1)
    cache_lines(args.output, "train", training_lines(DATA))
    cache_lines(args.output, "val", validation_lines(DATA))
    train(args.output, args.epochs)


if __name__ == "__main__":
    main()
