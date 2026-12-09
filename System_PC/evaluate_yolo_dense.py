"""在验证集挑选 YOLO 字框配置，再对独立测试集评估框选和整行识别。"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from synthesize_yolo_dense import CASES, HARD_CASES, HEIGHT, PC, SPACED_CASES, WIDTH

WEB = PC.parent / "handwriting_lab"
sys.path.insert(0, str(WEB))
from engine import crop_and_align, sorted_boxes
from preprocessing import limit_traj_only_points, render_multi, strokes_in_box, trajectory_features
from vendor.hanzi_model import HanziRecognizer

IOU = .65
CONFIDENCES = (.15, .25, .35, .45, .55, .65)


def read_examples(dataset, split):
    records = [json.loads(line) for line in (dataset / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
    images, trajectories = [], []
    for row in records:
        if "strokes" in row:
            strokes = [[{"x": x / (WIDTH - 1), "y": y / (HEIGHT - 1)} for x, y in stroke]
                       for stroke in row.pop("strokes")]
            images.append(render_multi(strokes))
            trajectories.append(strokes)
        else:
            path = dataset / "images" / split / f"{row['name']}.png"
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise OSError(f"无法读取 {path}。")
            images.append(image)
    return records, images, trajectories


def detect(weights, images, *, conf, iou, end2end, device=0):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    boxes = []
    for start in range(0, len(images), 32):
        sources = [cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) for image in images[start:start + 32]]
        results = model.predict(sources, imgsz=640, conf=conf, iou=iou, end2end=end2end,
                                device=device, verbose=False, save=False)
        boxes.extend([list(map(float, row[:5])) for row in result.boxes.data.cpu().tolist()] for result in results)
    return boxes


def select_boxes(boxes, threshold):
    return [sorted_boxes([[int(round(value)) for value in row[:4]] + row[4:]
                         for row in item if row[4] >= threshold]) for item in boxes]


def pair_ious(predictions, targets):
    if not predictions or not targets:
        return np.zeros((len(predictions), len(targets)))
    a = np.asarray(predictions, dtype=float)[:, None, :4]
    b = np.asarray(targets, dtype=float)[None, :, :]
    area = lambda lo, hi: np.prod(np.maximum(0., hi - lo), axis=-1)
    overlap = area(np.maximum(a[..., :2], b[..., :2]), np.minimum(a[..., 2:], b[..., 2:]))
    return overlap / np.maximum(1., area(a[..., :2], a[..., 2:]) + area(b[..., :2], b[..., 2:]) - overlap)


def groups(row):
    case = row["case"]
    categories = ["all", case]
    if case.startswith("connected_"):
        categories.append("connected_all")
    if len(row["boxes"]) == 2:
        categories.append(f"{case}_pair")
    return categories


def count_matches(overlaps):
    neighbors = [np.flatnonzero(row >= IOU).tolist() for row in overlaps]
    assigned = {}

    def assign(prediction, seen):
        for target in neighbors[prediction]:
            if target not in seen:
                seen.add(target)
                if target not in assigned or assign(assigned[target], seen):
                    assigned[target] = prediction
                    return True
        return False

    return sum(assign(index, set()) for index in range(len(neighbors)))


def detection_metrics(records, predictions):
    sums = defaultdict(lambda: np.zeros(7, dtype=np.int64))
    for row, boxes in zip(records, predictions, strict=True):
        n, m = len(row["boxes"]), len(boxes)
        overlaps = pair_ious(boxes, row["boxes"])
        matches = count_matches(overlaps)
        exact = m == n and bool((overlaps.diagonal() >= IOU).all())
        for group in groups(row):
            sums[group] += [1, n, m, matches, exact, m < n, m > n]
    return {
        group: {"images": int(lines), "glyphs": int(n), "matched": int(matched),
                "precision": float(100 * matched / max(1, m)), "recall": float(100 * matched / n),
                "all_boxes_correct": float(100 * exact / lines),
                "too_few": int(missing), "too_many": int(extra)}
        for group, (lines, n, m, matched, exact, missing, extra) in sums.items()
    }


def validation_score(metrics):
    hard = [metrics[case]["all_boxes_correct"] for case in dict.fromkeys(CASES + SPACED_CASES + HARD_CASES)
            if case != "regular" and case in metrics]
    return min(hard), sum(hard), metrics["regular"]["all_boxes_correct"]


def comparison_preview(path, records, images, old, new):
    def complete(predicted, row):
        return len(predicted) == len(row["boxes"]) and bool((pair_ious(predicted, row["boxes"]).diagonal() >= IOU).all())

    examples = []
    for case in dict.fromkeys(CASES + SPACED_CASES + HARD_CASES):
        matches = [i for i, row in enumerate(records) if row["case"] == case]
        if not matches:
            continue
        examples.append(next((i for i in matches if not complete(old[i], records[i])
                              and complete(new[i], records[i])), matches[0]))
    failure = next((i for i, row in enumerate(records)
                    if row["case"].startswith("connected") and not complete(new[i], row)), None)
    if failure is not None:
        examples.append(failure)
    panels = []
    for i in examples:
        case = records[i]["case"]
        columns = []
        for label, boxes in (("reference", records[i]["boxes"]), ("old", old[i]), ("new", new[i])):
            image = cv2.cvtColor(images[i], cv2.COLOR_GRAY2BGR)
            color = (103, 205, 121) if complete(boxes, records[i]) else (85, 91, 238)
            for x1, y1, x2, y2, *_ in boxes:
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
            image = cv2.copyMakeBorder(image, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(31, 26, 21))
            cv2.putText(image, f"{case} | {label} | {len(boxes)} boxes", (12, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (234, 234, 234), 1, cv2.LINE_AA)
            columns.append(image)
        panels.append(np.hstack(columns))
    ok, png = cv2.imencode(".png", np.vstack(panels))
    if ok:
        png.tofile(path)


def tune(records, images, candidates):
    results = []
    for weights, e2e, iou in candidates:
        all_boxes = detect(weights, images, conf=min(CONFIDENCES), iou=iou, end2end=e2e)
        for conf in CONFIDENCES:
            scores = detection_metrics(records, select_boxes(all_boxes, conf))
            results.append({"weights": str(weights.resolve()), "end2end": e2e, "iou": iou,
                            "conf": conf, "detection": scores})
        print("validation", weights.name, "end2end", e2e, "iou", iou, flush=True)
    best = max(results, key=lambda result: validation_score(result["detection"]))
    return {key: value for key, value in best.items() if key != "detection"}, results


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        next_row = [i]
        for j, y in enumerate(b, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (x != y)))
        row = next_row
    return row[-1]


def seq_input(strokes):
    limit = 768
    length = sum(map(len, strokes))
    features, mask, count = trajectory_features(strokes, max_len=max(limit, length))
    if count > limit:
        features, mask = limit_traj_only_points(features, mask, count, threshold=limit, target=limit)
    return features[:limit], mask[:limit]


@torch.inference_mode()
def recognize(recognizer, records, images, trajectories, predictions, *, separate_glyphs=None, decoded_lines=None):
    use_traj = recognizer.model_type == "traj_only"
    decoded = [[] for _ in records]
    pending = []
    gpu = recognizer.device

    def flush():
        if not pending:
            return
        if use_traj:
            x, mask = zip(*(features for _, features in pending))
            pred = recognizer.model(torch.from_numpy(np.stack(x)).to(gpu),
                                    torch.from_numpy(np.stack(mask)).to(gpu))
        else:
            x = np.stack([features for _, features in pending]).astype(np.float32) / 255.
            pred = recognizer.model(torch.from_numpy(x[:, None]).to(gpu))
        for (i, _), label in zip(pending, pred.argmax(dim=1).tolist(), strict=True):
            decoded[i].append(recognizer.id_to_char[label])
        pending.clear()

    for i, (image, strokes, boxes) in enumerate(zip(images, trajectories, predictions, strict=True)):
        for j, box in enumerate(boxes):
            box = box[:4]
            if use_traj:
                trajectory = (strokes_in_box(strokes, box, image.shape) if separate_glyphs is None
                              else separate_glyphs[i][j])
                if not trajectory:
                    flush()
                    decoded[i].append("□")
                    continue
                features = seq_input(trajectory)
            else:
                features = crop_and_align(image, box)
            pending.append((i, features))
            if len(pending) == (24 if use_traj else 64):
                flush()
    flush()
    sums = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for row, chars in zip(records, decoded, strict=True):
        target = row["text"]
        predicted = "".join(chars)
        if decoded_lines is not None:
            decoded_lines.append(predicted)
        distance = edit_distance(target, predicted)
        for group in groups(row):
            sums[group] += [1, len(target), target == predicted, distance]
    return {group: {"images": int(n), "glyphs": int(glyphs), "line_exact": float(100 * exact / n),
                    "character_error_rate": float(100 * edits / glyphs)}
            for group, (n, glyphs, exact, edits) in sums.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PC / "yolo_hanzi_dense_dataset")
    parser.add_argument("--run", type=Path, default=PC / "model_data_yolo_dense")
    parser.add_argument("--reference-report", type=Path)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.run / ".ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    old = WEB / "models/yolo_hanzi.pt"
    weight_dir = args.run / "train/weights"
    best = weight_dir / "best.pt"
    if not best.is_file():
        raise SystemExit("需要完成训练并生成 best.pt。")
    checkpoints = [best, *sorted(weight_dir.glob("epoch*.pt"))]
    validation, images, _ = read_examples(args.dataset, "val")
    chosen, validation_results = tune(validation, images,
        [(path, e2e, .75) for path in checkpoints for e2e in (True, False)])
    tuned_old, validation_old = tune(validation, images, [(old, False, .70)])
    selection = {"candidate": chosen, "old_tuned": tuned_old,
                 "candidate_trials": validation_results, "old_trials": validation_old}
    (args.run / "validation_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print("selected", json.dumps(chosen), flush=True)
    if args.validation_only:
        return

    from ultralytics.utils.torch_utils import strip_optimizer

    artifact = args.run / "yolo_hanzi_dense.pt"
    pending = artifact.with_suffix(".tmp.pt")
    if not strip_optimizer(chosen["weights"], s=str(pending)):
        raise ValueError("未能导出验收权重。")
    pending.replace(artifact)
    with artifact.open("rb") as stream:
        artifact_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    chosen = {**chosen, "weights": str(artifact.resolve())}
    records, images, trajectories = read_examples(args.dataset, "test")
    configurations = {
        "old_web": {"weights": str(old), "conf": .3, "iou": .70, "end2end": False},
        "old_tuned": tuned_old, "candidate": chosen,
    }
    if args.reference_report:
        previous = json.loads(args.reference_report.read_text(encoding="utf-8"))
        configurations["first_candidate"] = previous["configurations"]["candidate"]
    predictions, detection = {}, {}
    for name, settings in configurations.items():
        predictions[name] = select_boxes(detect(settings["weights"], images, conf=settings["conf"],
            iou=settings["iou"], end2end=settings["end2end"]), settings["conf"])
        detection[name] = detection_metrics(records, predictions[name])
        print("detection", name, json.dumps(detection[name]), flush=True)
    predictions["oracle_boxes"] = [row["boxes"] for row in records]
    recognition = {}
    for name, model in (("swin", "hanzi_swin.pth"), ("traj_only", "traj_only_density_v2.pth")):
        recognizer = HanziRecognizer(str(WEB / "models" / model), str(WEB / "models/label_map.json"))
        recognition[name] = {}
        variants = ("old_web", "candidate", "oracle_boxes")
        if args.reference_report:
            variants += ("first_candidate",)
        for key in variants:
            recognition[name][key] = recognize(recognizer, records, images, trajectories, predictions[key])
            print("recognition", name, key, json.dumps(recognition[name][key]), flush=True)
        del recognizer
    report = {"iou_threshold": IOU, "configurations": configurations, "detection": detection,
              "candidate_sha256": artifact_sha256,
              "recognition": recognition, "input": "held-out CASIA characters rendered through web canvas; joined synthetically"}
    (args.run / "test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    comparison_preview(args.run / "box_comparison.png", records, images, predictions["old_web"],
                       predictions["candidate"])


if __name__ == "__main__":
    main()
