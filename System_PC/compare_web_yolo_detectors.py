"""对照网页和密集 YOLO，沿用冻结的多字 TrajOnly 分字与识别配置。"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import os
from pathlib import Path
import time

import numpy as np
import torch

import benchmark_glyph_assignment as bench
from evaluate_bridge_cut import accepted, candidates, digest, load_json
from train_bridge_cut import DATA, DETECTOR, OUT
from vendor.bridge_cut_model import BridgeNet
from vendor.glyph_assignment import AssignmentSettings

WEB = bench.ev.WEB
WEB_MODELS = WEB / "models"
REPORT = DETECTOR.parents[3] / "web_detector_comparison_report.json"
NEW_SEED_OFFSET = 6


def merge_pairs(predictions, targets, overlaps):
    """找出同时吞入两个相邻字的框，排除已有独立匹配的重复大框。"""
    if not predictions or len(targets) < 2:
        return []
    predicted = np.asarray(predictions, dtype=float)[:, :4]
    truth = np.asarray(targets, dtype=float)[:, :4]
    centres = (truth[:, :2] + truth[:, 2:]) / 2
    lo = np.maximum(predicted[:, None, :2], truth[:, :2])
    hi = np.minimum(predicted[:, None, 2:], truth[:, 2:])
    coverage = np.maximum(0., hi - lo).prod(axis=2) / (truth[:, 2:] - truth[:, :2]).prod(axis=1)
    centre_inside = ((predicted[:, None, :2] <= centres) & (centres <= predicted[:, None, 2:])).all(axis=2)
    contains = (coverage >= .70) & centre_inside
    pairs = []
    for pred in range(len(predicted)):
        independent = np.delete(overlaps, pred, axis=0)
        for left in range(len(truth) - 1):
            right = left + 1
            if not contains[pred, left] or not contains[pred, right]:
                continue
            if bench.ev.count_matches(independent[:, left:right + 1]) == 2:
                continue
            enclosing = np.r_[np.minimum(truth[left, :2], truth[right, :2]),
                              np.maximum(truth[left, 2:], truth[right, 2:])]
            if bench.ev.pair_ious([predicted[pred]], [enclosing])[0, 0] >= .50:
                pairs.append([pred, left, right])
    return pairs


def measure_boxes(sample, predicted):
    truth = sample.row["boxes"]
    overlaps = bench.ev.pair_ious(predicted, truth)
    matches = bench.ev.count_matches(overlaps)
    n, m = len(truth), len(predicted)
    merges = merge_pairs(predicted, truth, overlaps)
    counts = {"images": 1, "glyphs": n, "predicted_boxes": m, "matched_boxes": matches,
              "unmatched_glyphs": n - matches, "fewer_box_lines": m < n, "extra_box_lines": m > n,
              "merge_lines": bool(merges), "merged_pairs": len(merges),
              "all_boxes_correct_lines": m == n and bool((overlaps.diagonal() >= bench.ev.IOU).all())}
    return counts, merges


def recognize(model, bridge, samples, boxes, device, settings, threshold):
    proposed, _ = candidates(bridge, samples, boxes, device)
    options, _ = bench.geometry_options(samples, boxes, settings, learned=accepted(proposed, threshold))
    predictions = bench.classify(model, samples, [[option.glyphs for option in line] for line in options])
    chosen = bench.rerank(options, predictions, settings)
    text = bench.join_predictions([line[i] for line, i in zip(predictions, chosen, strict=True)])
    return text, [len(line[i].cuts) for line, i in zip(options, chosen, strict=True)]


def evaluate(method, samples, model, bridge, device, settings, threshold, detect_device):
    start = time.perf_counter()
    images = [bench.ev.render_multi(sample.strokes) for sample in samples]
    raw = bench.ev.detect(method["weights"], images, **method["inference"], device=detect_device)
    boxes = bench.ev.select_boxes(raw, method["inference"]["conf"])
    text, cuts = recognize(model, bridge, samples, boxes, device, settings, threshold)
    sums, rows = defaultdict(Counter), []
    for sample, predicted, answer, cut_count in zip(samples, boxes, text, cuts, strict=True):
        counts, merges = measure_boxes(sample, predicted)
        for group in bench.ev.groups(sample.row):
            sums[group].update(counts)
        rows.append({"name": sample.row["name"], "case": sample.row["case"], "expected": sample.row["text"],
                     "text": answer, "truth_boxes": sample.row["boxes"], "boxes": [box[:4] for box in predicted],
                     "fewer_boxes": counts["fewer_box_lines"], "merge_pairs": merges,
                     "unmatched_glyphs": counts["unmatched_glyphs"], "cuts": cut_count})
    result = {"detection": dict(sums), "recognition": bench.text_scores(samples, text), "rows": rows,
              "seconds": time.perf_counter() - start}
    print(method["name"], "rows", len(samples), result["detection"]["all"],
          result["recognition"]["all"], flush=True)
    return result


def verify_browser_capture(capture, earlier, samples, baseline):
    old = {row["sample"]: row for row in earlier["tested"]}
    replayed = {row["sample"]: row for row in capture["tested"]}
    if replayed.keys() != old.keys() or len(replayed) != len(samples):
        raise ValueError("没有完整重放上一轮的浏览器样本。")
    for sample, row in zip(samples, baseline["rows"], strict=True):
        name = sample.row["name"]
        source, saved = replayed[name], old[name]
        if (source["predicted"], source["boxes"], source["point_count"]) != (
                saved["predicted"], saved["boxes"], saved["point_count"]):
            raise ValueError(f"浏览器回放与上轮记录不一致 {name}")
        if (row["text"], row["boxes"]) != (source["predicted"], source["boxes"]):
            raise ValueError(f"离线网页基线与浏览器不一致 {name}: {row}")


def run_set(methods, samples, model, bridge, device, settings, threshold, detect_device):
    return {method["name"]: evaluate(method, samples, model, bridge, device, settings, threshold, detect_device)
            for method in methods}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--browser-only", action="store_true")
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.browser_only and not args.capture:
        parser.error("--browser-only 需要 --capture。")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(DETECTOR.parents[3] / ".ultralytics"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    from ultralytics import __version__ as ultralytics_version
    bench.ev.cv2.setNumThreads(1)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    live_weights = WEB_MODELS / "yolo_hanzi.pt"
    live_config = {"conf": .30, "iou": .70, "end2end": None}
    dense_config = load_json(DETECTOR.parents[3] / "experiment.json")["inference"]
    methods = [{"name": "web", "weights": live_weights, "inference": live_config},
               {"name": "dense_same_settings", "weights": DETECTOR, "inference": live_config},
               {"name": "dense_validated_settings", "weights": DETECTOR, "inference": dense_config}]
    gate = load_json(OUT / "false_cut_gate_report.json")
    threshold = gate["validation"]["selected"]["threshold"]
    baseline = load_json(OUT / "test_report.json")
    settings = AssignmentSettings(**{**baseline["conservative_settings"], "split": baseline["selected"]["penalty"]})
    cutter_weight = WEB_MODELS / "traj_bridge_cut_v1.pt"
    traj_weight = WEB_MODELS / "traj_only_density_v2.pth"
    label_map = WEB_MODELS / "label_map.json"
    hashes = {path.name: digest(path) for path in (live_weights, DETECTOR, cutter_weight, traj_weight, label_map)}
    expected = gate["weights_sha256"]
    if hashes[cutter_weight.name] != expected["best.pt"] or any(hashes[path.name] != expected[path.name]
                                                                 for path in (DETECTOR, traj_weight, label_map)):
        raise ValueError("本次对照的权重与冻结发布不一致。")
    bridge = BridgeNet().to(device).eval()
    bridge.load_state_dict(torch.load(cutter_weight, map_location="cpu", weights_only=True)["model"])
    model = bench.ev.HanziRecognizer(str(traj_weight), str(label_map))
    report = {"methods": {m["name"]: {"weights": str(m["weights"]), **m["inference"]} for m in methods},
              "weights_sha256": hashes, "bridge_threshold": threshold, "ultralytics_version": ultralytics_version,
              "matching_iou": bench.ev.IOU, "merge_coverage_each": .70, "merge_enclosing_iou": .50}
    if args.output.exists():
        old = load_json(args.output)
        if any(old.get(key) != value for key, value in report.items()):
            raise ValueError("无法向配置不同的旧报告追加结果。")
        report = old
    capture = load_json(args.capture) if args.capture else None
    if args.browser_only and "browser_replay" in report:
        return
    if "independent" in report and (not capture or "browser_replay" in report):
        return
    excluded = set()
    for offset in range(NEW_SEED_OFFSET + 1):
        seed = bench.FRESH_SEED + offset
        samples = bench.replay(DATA, "test", fresh=True, fresh_seed=seed, additional_excluded=excluded)
        sources = {tuple(source) for sample in samples for source in sample.row["source"]}
        if not sources.isdisjoint(excluded):
            raise ValueError("复测样本复用了先前的源点迹。")
        if offset == 0 and capture and "browser_replay" not in report:
            by_name = {sample.row["name"]: sample for sample in samples}
            replay = [replace(by_name[row["sample"]], strokes=row["strokes"]) for row in capture["tested"]]
            result = run_set(methods, replay, model, bridge, device, settings, threshold, "cpu")
            verify_browser_capture(capture, load_json(WEB / "runtime/bridge_web_smoke_report.json"), replay, result["web"])
            report["browser_replay"] = {"samples": len(replay), "capture_matches_previous": True,
                                        "capture": capture["tested"], "methods": result}
            bench.write_report(args.output, report)
            del by_name
            if args.browser_only or "independent" in report:
                return
        if offset < NEW_SEED_OFFSET:
            excluded.update(sources)
            del samples
    print("independent seed", seed, "prior sources excluded", len(excluded), flush=True)
    result = run_set(methods, samples, model, bridge, device, settings, threshold, str(device))
    report["independent"] = {"samples": len(samples), "seed": seed, "distinct_source_glyphs": len(sources),
                             "prior_source_glyphs_excluded": len(excluded), "detector_device": str(device), "methods": result}
    bench.write_report(args.output, report)


if __name__ == "__main__":
    main()
