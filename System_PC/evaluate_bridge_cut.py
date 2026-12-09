"""冻结字框与识别权重，对照离线连笔切点模型和既有规则。"""
import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import time

import torch

import benchmark_glyph_assignment as bench
from vendor.bridge_cut_model import BridgeNet, predict_windows, windows_for_line
from vendor.glyph_assignment import AssignmentSettings, prepare_strokes
from refine_glyph_cuts import OVERLAP, SHORT, evaluate, fixed_boxes, gated_rescue, summary
from train_bridge_cut import DATA, DETECTOR, OUT


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def candidates(model, samples, boxes, device):
    start = time.perf_counter()
    result = [dict() for _ in samples]
    for begin in range(0, len(samples), 48):
        windows, lines = [], []
        for i in range(begin, min(begin + 48, len(samples))):
            paths = prepare_strokes(samples[i].strokes, bench.SHAPE)
            for window in windows_for_line(paths, boxes[i]):
                lines.append(i)
                windows.append(window)
        for window, stroke, cut in predict_windows(model, windows, device):
            key = (stroke, cut[0], cut[1])
            row = result[lines[window]]
            if key not in row or cut[-1] > row[key][-1]:
                row[key] = cut
    return result, time.perf_counter() - start


def accepted(rows, threshold):
    result = []
    for row in rows:
        strokes = defaultdict(list)
        for (stroke, _, _), cut in row.items():
            if cut[-1] >= threshold:
                strokes[stroke].append(cut)
        result.append(strokes)
    return result


def learned_view(recognizer, samples, boxes, conservative, rows, threshold, penalty):
    return bench.score_view(recognizer, samples, boxes, replace(conservative, split=penalty),
                            learned=accepted(rows, threshold))[0]


def tune(recognizer, model, device, conservative, output):
    samples = bench.replay(DATA, "val")
    boxes = fixed_boxes(DETECTOR, samples)
    baseline, _ = evaluate(recognizer, samples, boxes, conservative)
    baseline = summary(baseline)
    rows, seconds = candidates(model, samples, boxes, device)
    overlap_limit = baseline["overlap_false_cut_lines"] + 20
    trials = []
    for threshold in (.40, .60, .78, .90, .96):
        for penalty in (.06, .15):
            variants, _ = bench.geometry_options(samples, boxes, replace(conservative, split=penalty),
                                                  learned=accepted(rows, threshold))
            stats, _ = bench.geometry_scores(samples, boxes, [row[0] for row in variants],
                                             [sample.row["text"] for sample in samples])
            trials.append({"threshold": threshold, "penalty": penalty,
                           "geometry_short_cut_f1": stats[SHORT]["bridge_f1"],
                           "geometry_overlap_false_cuts": stats[OVERLAP]["false_cut_line"]})
    trials.sort(key=lambda row: (row["geometry_overlap_false_cuts"] <= overlap_limit,
                                 row["geometry_short_cut_f1"]), reverse=True)
    for row in trials[:3]:
        view = learned_view(recognizer, samples, boxes, conservative, rows, row["threshold"], row["penalty"])
        row.update(summary(view))
        print("validation", row, flush=True)
    selected = max(trials[:3], key=lambda row: (
        row["overlap_false_cut_lines"] <= overlap_limit,
        row["short_line_exact"] >= baseline["short_line_exact"] - 1.,
        row["short_cut_f1"], row["short_line_exact"]))
    locked = {key: selected[key] for key in ("threshold", "penalty")}
    bench.write_report(output / "validation_selection.json", {"selected": locked, "trials": trials,
                       "conservative": baseline, "candidate_seconds": seconds, "samples": len(samples),
                       "overlap_false_cut_limit": overlap_limit, "allowed_short_exact_drop_pp": 1})
    return locked


def evaluate_cohort(recognizer, model, device, samples, strict_config, anchored_config, rescue_threshold, locked):
    boxes = fixed_boxes(DETECTOR, samples)
    strict, strict_trace = evaluate(recognizer, samples, boxes, strict_config)
    _, anchored_trace = evaluate(recognizer, samples, boxes, anchored_config)
    rescue = gated_rescue(samples, boxes, strict_trace, anchored_trace, rescue_threshold)
    print("conservative", summary(strict), "restricted rescue", summary(rescue), flush=True)
    rows, seconds = candidates(model, samples, boxes, device)
    learned = learned_view(recognizer, samples, boxes, strict_config, rows, **locked)
    learned["timing"]["candidate_seconds"] = seconds
    print("learned", summary(learned), flush=True)
    return {"samples": len(samples), "conservative": strict, "restricted_rescue": rescue, "learned": learned}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output
    os.environ.setdefault("YOLO_CONFIG_DIR", str(DETECTOR.parents[3] / ".ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    torch.set_num_threads(4)
    bench.ev.cv2.setNumThreads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight = output / "best.pt"
    frozen = bench.ev.WEB / "models/traj_only_density_v2.pth"
    label_map = bench.ev.WEB / "models/label_map.json"
    checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
    model = BridgeNet().to(device).eval()
    model.load_state_dict(checkpoint["model"])
    recognizer = bench.ev.HanziRecognizer(str(frozen), str(label_map))
    prior = DETECTOR.parents[3]
    strict_config, anchored_config = (AssignmentSettings(**load_json(prior / "glyph_cut_anchored_report.json")["settings"][name])
                                      for name in ("conservative", "refined"))
    rescue_threshold = load_json(prior / "glyph_cut_rescue_report.json")["threshold"]
    metadata = {"epoch": checkpoint["epoch"], "parameters": sum(p.numel() for p in model.parameters()),
                "validation_window_f1": checkpoint["window_f1"],
                "weights_sha256": {path.name: digest(path) for path in (weight, frozen, DETECTOR, label_map)}}
    report_path = output / "test_report.json"
    if report_path.exists():
        report = load_json(report_path)
        if report["model"] != metadata:
            raise RuntimeError("已打开测试集的对照不能更换权重。")
        locked = report["selected"]
    else:
        locked = tune(recognizer, model, device, strict_config, output)
        report = {"model": metadata, "selected": locked, "conservative_settings": asdict(strict_config),
                  "anchored_settings": asdict(anchored_config), "rescue_threshold": rescue_threshold, "sets": {}}
        bench.write_report(report_path, report)
    print("locked", locked, flush=True)
    excluded = set()
    for offset in range(5):
        seed = bench.FRESH_SEED + offset
        samples = bench.replay(DATA, "test", fresh=True, fresh_seed=seed, additional_excluded=excluded)
        sources = {tuple(source) for sample in samples for source in sample.row["source"]}
        if not excluded.isdisjoint(sources):
            raise RuntimeError("独立样本复用了先前测试集的源点迹。")
        excluded.update(sources)
        name = {1: "same_1500", 4: "new_1500"}.get(offset)
        if name is None or name in report["sets"]:
            continue
        print(name, seed, flush=True)
        result = evaluate_cohort(recognizer, model, device, samples, strict_config, anchored_config,
                                 rescue_threshold, locked)
        report["sets"][name] = {"seed": seed, "distinct_source_glyphs": len(sources), **result}
        bench.write_report(report_path, report)


if __name__ == "__main__":
    main()
