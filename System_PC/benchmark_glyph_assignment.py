"""冻结权重和合成样本，评估离线笔段归属与跨字切点。"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import evaluate_yolo_dense as ev
from vendor.glyph_assignment import AssignmentSettings, Span, arc_positions, choose_recognition, separate_glyphs
from synthesize_yolo_dense import HARD_CASES, HEIGHT, PC, WIDTH, character_pool, make_line

SHAPE = (HEIGHT, WIDTH)
TARGETS = ("overlap_multi", "connected_short")
CONTROLS = ("regular", "tight_separate")
FRESH_COUNTS = (400, 300, 400, 200, 100, 100)
FRESH_SEED = 20261123


@dataclass
class Sample:
    row: dict
    strokes: list
    truth: tuple
    oracle: list


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def all_sources(root, parts):
    return {tuple(source) for part in parts for row in rows(root / f"{part}.jsonl") for source in row["source"]}


def packed(stroke, dx, dy):
    return [{"x": x / dx, "y": y / dy} for x, y in np.round(stroke, 3).tolist()]


def build_sample(row, info, strokes):
    truth = []
    for index, (stroke, intervals) in enumerate(zip(strokes, info["stroke_truth"], strict=True)):
        arc = arc_positions(np.round(stroke, 3).astype(float))
        truth.extend(Span(index, float(arc[start]), float(arc[end]), owner, neighbor)
                     for start, end, owner, neighbor in intervals)
    scale = max(WIDTH - 1, HEIGHT - 1)
    return Sample(row, [packed(stroke, WIDTH - 1, HEIGHT - 1) for stroke in strokes], tuple(truth),
                  [[packed(stroke, scale, scale) for stroke in glyph] for glyph in info["glyph_strokes"]])


def replay(dataset, part, fresh=False, *, fresh_seed=FRESH_SEED, additional_excluded=()):
    manifest = json.loads((dataset / "dataset_manifest.json").read_text(encoding="utf-8"))
    config = manifest["settings"]
    if tuple(config["cases"]) != HARD_CASES or config["canvas"] != [WIDTH, HEIGHT]:
        raise ValueError("需要固定的扩量实验数据集。")
    exclude = set().union(*(all_sources(Path(root), ("val", "test")) for root in config["exclude_evaluation"]))
    if fresh:
        exclude.update(all_sources(dataset, ("val", "test")))
        exclude.update(additional_excluded)
        counts = FRESH_COUNTS
        rng = np.random.default_rng(fresh_seed)
    else:
        counts = [config["counts"][part] * weight // 9 for weight in (2, 2, 2, 1, 1, 1)]
        rng = np.random.default_rng([config["seed"], ("train", "val", "test").index(part), 3])
    pool = character_pool(Path(config["source"]), "test", manifest["source_shards"][part],
                          rng, 240, excluded=exclude)
    plan = np.repeat(HARD_CASES, counts)
    rng.shuffle(plan)
    archived = (None for _ in plan) if fresh else rows(dataset / f"{part}.jsonl")
    samples = []
    for index, (case, row) in enumerate(zip(plan, archived, strict=True)):
        for _ in range(100):
            result = make_line(pool, str(case), rng, training=False, include_glyphs=True, include_truth=True)
            if result is not None:
                break
        if result is None:
            raise ValueError(f"{part} {index} 无法还原。")
        image, _, info, strokes = result
        if fresh:
            row = {"name": f"fresh-{index:04d}", **{key: info[key] for key in ("case", "text", "boxes", "source")}}
        else:
            if (row["name"] != f"{index:06d}" or any(row[key] != json.loads(json.dumps(info[key]))
                    for key in ("case", "text", "boxes", "source", "bridges", "bridge_lengths_px"))):
                raise ValueError(f"{part} {index} 的合成元数据不一致。")
            if "strokes" in row and row.pop("strokes") != [np.round(stroke, 3).tolist() for stroke in strokes]:
                raise ValueError(f"{part} {index} 的点迹不一致。")
            if part == "val":
                png = dataset / "images/val" / f"{row['name']}.png"
                stored = ev.cv2.imdecode(np.fromfile(png, dtype=np.uint8), ev.cv2.IMREAD_GRAYSCALE)
                if not np.array_equal(stored, image):
                    raise ValueError(f"{part} {index} 的渲染图不一致。")
        samples.append(build_sample(row, info, strokes))
    return samples


def glyph_key(glyph):
    return tuple(tuple((p["x"], p["y"]) for p in stroke) for stroke in glyph)


@torch.inference_mode()
def classify(model, samples, proposals, *, primed=None):
    """同一行的同一字只做一次 TrajOnly 推理。"""
    output, batch = [], []

    def flush():
        features, masks = zip(*(ev.seq_input(glyph) for _, glyph in batch))
        logits = model.model(torch.from_numpy(np.stack(features)).to(model.device),
                             torch.from_numpy(np.stack(masks)).to(model.device))
        scores, labels = logits.log_softmax(dim=1).max(dim=1)
        for (target, _), char, score in zip(batch, labels.tolist(), scores.tolist(), strict=True):
            target.extend((model.id_to_char[char], score))
        batch.clear()

    for i, (_, options) in enumerate(zip(samples, proposals, strict=True)):
        cache, variants = {}, []
        if primed is not None:
            cache.update((glyph_key(glyph), value) for glyph, value in zip(options[0], primed[i], strict=True) if glyph)
        for glyphs in options:
            result = []
            for glyph in glyphs:
                if not glyph:
                    result.append(["□", -4.])
                    continue
                # 字形完全相同才共享推理，避免把近似切点当成同一输入。
                key = glyph_key(glyph)
                target = cache.get(key)
                if target is None:
                    target = cache[key] = []
                    batch.append((target, glyph))
                    if len(batch) == 24:
                        flush()
                result.append(target)
            variants.append(result)
        output.append(variants)
    if batch:
        flush()
    return output


def text_scores(samples, strings):
    totals = defaultdict(Counter)
    for sample, text in zip(samples, strings, strict=True):
        expected = sample.row["text"]
        errors = ev.edit_distance(expected, text)
        for group in ev.groups(sample.row):
            totals[group].update(images=1, glyphs=len(expected), correct=text == expected, edits=errors)
    return {name: dict(values, line_exact=100 * values["correct"] / values["images"],
                       character_error_rate=100 * values["edits"] / values["glyphs"])
            for name, values in totals.items()}


def join_predictions(options):
    return ["".join(value[0] for value in line) for line in options]


def crop_line(sample, boxes):
    return [ev.strokes_in_box(sample.strokes, box[:4], SHAPE) for box in boxes]


def geometry_options(samples, boxes, settings, learned=None):
    start = time.perf_counter()
    result, timings = [], []
    for i, (sample, row) in enumerate(zip(samples, boxes, strict=True)):
        tick = time.perf_counter()
        result.append(separate_glyphs(sample.strokes, row, SHAPE, settings,
                                      learned=None if learned is None else learned[i]))
        timings.append((time.perf_counter() - tick) * 1000)
    return result, {"total_seconds": time.perf_counter() - start, "p50_ms": float(np.median(timings)),
                    "p95_ms": float(np.percentile(timings, 95))}


def rerank(options, inference, settings):
    choices = []
    for candidates, variants in zip(options, inference, strict=True):
        changed = [j for j in range(len(candidates[0].glyphs))
                   if any(c.glyphs[j] != candidates[0].glyphs[j] for c in candidates[1:])]
        scores = [float(np.mean([candidate[j][1] for j in changed])) for candidate in variants] if changed else []
        choices.append(choose_recognition(candidates, scores, settings))
    return choices


def detection_mapping(boxes, expected):
    overlaps = ev.pair_ious(boxes, expected)
    if len(boxes) == len(expected) and np.all(overlaps.diagonal() >= ev.IOU):
        return list(range(len(boxes))), False
    states = {0: (0., [])}
    for values in overlaps:
        next_states = {}
        for used, (cost, mapping) in states.items():
            for j, iou in [(-1, 0.)] + [(j, value) for j, value in enumerate(values) if value >= ev.IOU]:
                if j >= 0 and used & (1 << j):
                    continue
                mask = used if j < 0 else used | (1 << j)
                score = cost + iou
                if mask not in next_states or score > next_states[mask][0]:
                    next_states[mask] = score, mapping + [j]
        states = next_states
    best = max(states, key=lambda used: (used.bit_count(), states[used][0]))
    return states[best][1], True


def ownership(sample, assignment, mapping, tolerance):
    by_stroke = defaultdict(list)
    for span in assignment.spans:
        by_stroke[span.stroke].append(span)
    counter = Counter()
    endpoint_errors = []
    used = set()
    for true in sample.truth:
        predicted = by_stroke[true.stroke]
        if true.neighbor >= 0:
            counter["true_cuts"] += 1
            candidates = [(max(abs(p.start - true.start), abs(p.end - true.end)), j, p)
                          for j, p in enumerate(predicted)
                          if p.neighbor >= 0 and (true.stroke, j) not in used
                          and (mapping[p.owner], mapping[p.neighbor]) == (true.owner, true.neighbor)]
            if candidates:
                error, j, p = min(candidates)
                endpoint_errors.extend((abs(p.start - true.start), abs(p.end - true.end)))
                if error <= tolerance:
                    used.add((true.stroke, j))
                    counter["matched_cuts"] += 1
            continue
        length = true.end - true.start
        counter["ink"] += length
        covered = 0.
        for span in predicted:
            area = max(0., min(span.end, true.end) - max(span.start, true.start))
            covered += area
            if span.neighbor >= 0:
                counter["deleted_ink"] += area
            elif mapping[span.owner] == true.owner:
                counter["correct_ink"] += area
        counter["unassigned_ink"] += max(0., length - covered)
    counter["predicted_cuts"] = len(assignment.cuts)
    return counter, endpoint_errors


def geometry_scores(samples, boxes, assignments, strings):
    totals, errors, examples = defaultdict(Counter), defaultdict(list), defaultdict(list)
    for sample, row, assignment, text in zip(samples, boxes, assignments, strings, strict=True):
        mapping, detector_error = detection_mapping(row, sample.row["boxes"])
        tolerance = max(3., .05 * float(np.median([b[3] - b[1] for b in sample.row["boxes"]])))
        data, endpoint = ownership(sample, assignment, mapping, tolerance)
        data.update(images=1, detector_errors=detector_error, detector_fewer=len(row) < len(sample.row["boxes"]),
                    detector_more=len(row) > len(sample.row["boxes"]), ambiguous=assignment.ambiguous,
                    empty_boxes=len(assignment.empty_boxes),
                    false_cut_line=bool(assignment.cuts) and data["true_cuts"] == 0)
        for group in ev.groups(sample.row):
            totals[group].update(data)
            errors[group].extend(endpoint)
        if text != sample.row["text"]:
            reason = ("detection" if detector_error else
                      "cut" if data["matched_cuts"] < max(data["true_cuts"], data["predicted_cuts"]) else
                      "ownership" if data["correct_ink"] < .95 * data["ink"] else "recognition")
            if len(examples[reason]) < 8:
                examples[reason].append({"name": sample.row["name"], "case": sample.row["case"],
                                         "expected": sample.row["text"], "predicted": text,
                                         "boxes": row, "cuts": [asdict(cut) for cut in assignment.cuts],
                                         "true_cuts": [asdict(cut) for cut in sample.truth if cut.neighbor >= 0]})
    stats = {}
    for group, counts in totals.items():
        tp, pr, gt = (counts[key] for key in ("matched_cuts", "predicted_cuts", "true_cuts"))
        ink = counts["ink"]
        endpoints = errors[group]
        stats[group] = dict(counts,
            ownership_accuracy=100 * counts["correct_ink"] / max(ink, 1e-8),
            deleted_ink_percent=100 * counts["deleted_ink"] / max(ink, 1e-8),
            bridge_precision=tp / pr if pr else None, bridge_recall=tp / gt if gt else None,
            bridge_f1=2 * tp / (pr + gt) if pr + gt else None,
            endpoint_error_p50_px=float(np.median(endpoints)) if endpoints else None,
            endpoint_error_p90_px=float(np.percentile(endpoints, 90)) if endpoints else None)
    return stats, examples


def score_view(model, samples, boxes, settings, *, oracle=False, diagnose=True, trace=None, learned=None):
    options, timing = geometry_options(samples, boxes, settings, learned=learned)
    start = time.perf_counter()
    baseline = classify(model, samples, [[crop_line(sample, row)] for sample, row in zip(samples, boxes, strict=True)])
    baseline_text = join_predictions([x[0] for x in baseline])
    first = classify(model, samples, [[c[0].glyphs] for c in options])
    plain_text = join_predictions([x[0] for x in first])
    recognition_start = time.perf_counter()
    ambiguous = [i for i, c in enumerate(options) if len(c) > 1]
    extra = classify(model, [samples[i] for i in ambiguous],
                     [[c.glyphs for c in options[i]] for i in ambiguous],
                     primed=[first[i][0] for i in ambiguous])
    full = list(first)
    for i, predictions in zip(ambiguous, extra, strict=True):
        full[i] = predictions
    timing["review_seconds"] = time.perf_counter() - recognition_start
    timing["reviewed_lines"] = len(ambiguous)
    timing["recognition_seconds_including_baseline_and_review"] = time.perf_counter() - start
    choices = rerank(options, full, settings)
    reviewed_text = join_predictions([row[choice] for row, choice in zip(full, choices, strict=True)])
    selected = [row[i] for row, i in zip(options, choices, strict=True)]
    if trace is not None:
        trace.update(assignments=selected, text=reviewed_text,
                     inference=[row[i] for row, i in zip(full, choices, strict=True)])
    timing["changed_by_review"] = sum(choice != 0 for choice in choices)
    out = {"crop": text_scores(samples, baseline_text), "geometry": text_scores(samples, plain_text),
           "review": text_scores(samples, reviewed_text), "timing": timing}
    if oracle:
        clean = classify(model, samples, [[sample.oracle] for sample in samples])
        out["oracle"] = text_scores(samples, join_predictions([x[0] for x in clean]))
    if diagnose:
        out["geometry_segments"], _ = geometry_scores(samples, boxes, [row[0] for row in options], plain_text)
        out["review_segments"], out["examples"] = geometry_scores(samples, boxes, selected, reviewed_text)
    return out, options, full


def tune(model, samples):
    grid = (AssignmentSettings(temporal=.05, switch=.10, split=.07),
            AssignmentSettings(temporal=.08, switch=.15, split=.045),
            AssignmentSettings(temporal=.12, switch=.20, split=.085),
            AssignmentSettings(temporal=.10, switch=.24, split=.06),
            AssignmentSettings(temporal=.25, switch=.29, split=.105),
            AssignmentSettings(temporal=.38, switch=.40, split=.075))
    boxes = [sample.row["boxes"] for sample in samples]
    trials = []
    for settings in grid:
        out, options, full = score_view(model, samples, boxes, settings, diagnose=False)
        for ambiguity in (.015, .035):
            narrow = [[c for c in row if c.cost - row[0].cost <= ambiguity] for row in options]
            options_scores = [scores[:len(row)] for scores, row in zip(full, narrow, strict=True)]
            for strength in (.02, .05, .08):
                chosen = replace(settings, ambiguity=ambiguity, recognition=strength)
                indices = rerank(narrow, options_scores, chosen)
                text = join_predictions([scores[i] for scores, i in zip(options_scores, indices, strict=True)])
                scores = text_scores(samples, text)
                regressions = [scores[g]["line_exact"] - out["crop"][g]["line_exact"] for g in CONTROLS]
                gains = [scores[g]["line_exact"] - out["crop"][g]["line_exact"] for g in TARGETS]
                key = (min(regressions) >= -1., min(gains), sum(gains), min(regressions))
                trials.append((key, chosen, {g: scores[g]["line_exact"] for g in (*TARGETS, *CONTROLS)}))
        print("validation", asdict(settings), {g: out["geometry"][g]["line_exact"] for g in TARGETS}, flush=True)
    _, best, _ = max(trials, key=lambda item: item[0])
    return best, [{"settings": asdict(chosen), "line_exact": scores, "key": key}
                  for key, chosen, scores in trials]


def metric(view, strategy, group):
    return view[strategy][group]["line_exact"]


def acceptance(gt, predicted):
    return {
        "half_oracle_gain": {g: metric(gt, "review", g) - metric(gt, "crop", g)
                             >= .5 * (metric(gt, "oracle", g) - metric(gt, "crop", g)) for g in TARGETS},
        "yolo_hard_improved": {g: metric(predicted, "review", g) > metric(predicted, "crop", g) for g in TARGETS},
        "yolo_controls_preserved": {g: metric(predicted, "review", g) >= metric(predicted, "crop", g) - 1.
                                    for g in CONTROLS},
    }


def write_report(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def confirm_conservative(model, dataset, output, detector, baseline):
    study = json.loads((output / "glyph_assignment_cut_study.json").read_text(encoding="utf-8"))
    validation = study["base"]["validation"]
    eligible = []
    for name, entry in study.items():
        if not name.startswith("strict"):
            continue
        view = entry["validation"]
        if any(metric(view, "review", g) < metric(validation, "crop", g)
               + .5 * (metric(validation, "oracle", g) - metric(validation, "crop", g)) for g in TARGETS):
            continue
        if any(metric(view, "review", g) < metric(validation, "crop", g) - 1. for g in CONTROLS):
            continue
        cut = view["review_segments"]["connected_short"]
        eligible.append((cut["bridge_f1"], -view["review_segments"]["overlap_multi"]["false_cut_line"], name))
    if not eligible:
        print("保守版本未在验证集达到识字门槛，保留原确认集结果。", flush=True)
        return
    _, _, name = max(eligible)
    settings = AssignmentSettings(**study[name]["settings"])
    print("locked conservative policy", name, asdict(settings), flush=True)
    prior = replay(dataset, "test", fresh=True)
    excluded = {tuple(source) for sample in prior for source in sample.row["source"]}
    del prior
    samples = replay(dataset, "test", fresh=True, fresh_seed=FRESH_SEED + 1, additional_excluded=excluded)
    target_boxes = [sample.row["boxes"] for sample in samples]
    images = [ev.render_multi(sample.strokes) for sample in samples]
    predicted = ev.select_boxes(ev.detect(detector, images, conf=.55, iou=.75, end2end=False), .55)
    predicted = [[box for box in row if box[2] > box[0] and box[3] > box[1]] for row in predicted]
    result = {"seed": FRESH_SEED + 1, "images": len(samples), "policy": name, "variants": {}}
    for key, config in (("base", baseline), ("conservative", settings)):
        gt, _, _ = score_view(model, samples, target_boxes, config, oracle=True)
        yolo, _, _ = score_view(model, samples, predicted, config)
        result["variants"][key] = {"settings": asdict(config), "ground_truth": gt, "yolo": yolo,
                                   "acceptance": acceptance(gt, yolo)}
        print("new confirmation", key, {g: yolo["review"][g]["line_exact"] for g in TARGETS}, flush=True)
    write_report(output / "glyph_assignment_conservative_confirmation.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PC / "yolo_hanzi_dense_ablation_dataset")
    parser.add_argument("--output", type=Path, default=PC / "model_data_yolo_dense_ablation")
    parser.add_argument("--tune-only", action="store_true")
    parser.add_argument("--retune", action="store_true", help="仅在打开测试集前重跑验证集选参")
    parser.add_argument("--cut-study", action="store_true", help="仅在验证集审计切笔规则")
    parser.add_argument("--confirm-conservative", action="store_true", help="用另一批点迹对照验证集选出的保守规则")
    args = parser.parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.output / ".ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    torch.set_num_threads(4)
    ev.cv2.setNumThreads(1)
    path = ev.WEB / "models/traj_only_density_v2.pth"
    detector = args.output / "expanded/train/weights/last.pt"
    model = ev.HanziRecognizer(str(path), str(ev.WEB / "models/label_map.json"))
    locked = args.output / "glyph_assignment_settings.json"
    if args.retune and (args.output / "automatic_glyph_assignment_report.json").exists():
        raise ValueError("测试已开始，已有报告的实验不能重新选参。")
    if locked.exists() and not args.retune:
        settings = AssignmentSettings(**json.loads(locked.read_text(encoding="utf-8"))["selected"])
    else:
        settings, trials = tune(model, replay(args.dataset, "val"))
        write_report(locked, {"selected": asdict(settings), "validation_trials": trials})
    print("locked settings", asdict(settings), flush=True)
    if args.confirm_conservative:
        confirm_conservative(model, args.dataset, args.output, detector, settings)
        return
    if args.cut_study:
        samples = replay(args.dataset, "val")
        target_boxes = [sample.row["boxes"] for sample in samples]
        study_path = args.output / "glyph_assignment_cut_study.json"
        study = json.loads(study_path.read_text(encoding="utf-8")) if study_path.exists() else {}
        policies = {"base": settings, "smooth": replace(settings, cut_policy="smooth"),
                    "strict": replace(settings, cut_policy="strict", split=.12),
                    "whole": replace(settings, cut_policy="whole"),
                    "strict_low": replace(settings, cut_policy="strict", split=.085),
                    "strict_mid": replace(settings, cut_policy="strict", split=.10)}
        for name, trial in policies.items():
            if name in study and study[name]["settings"] == asdict(trial):
                continue
            view, _, _ = score_view(model, samples, target_boxes, trial, oracle=not study)
            study[name] = {"settings": asdict(trial), "validation": view}
            print("cut audit", name, {group: {
                "line_exact": view["review"][group]["line_exact"],
                "false_cut_lines": view["review_segments"][group]["false_cut_line"],
                "bridge_f1": view["review_segments"][group]["bridge_f1"]} for group in TARGETS}, flush=True)
        write_report(study_path, study)
        return
    if args.tune_only:
        return
    weights = {}
    for name, file in (("traj_only", path), ("yolo", detector)):
        with file.open("rb") as stream:
            weights[name] = {"path": str(file), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    report = {"settings": asdict(settings), "weights": weights, "fresh_seed": FRESH_SEED, "sets": {}}
    for part in ("regression", "fresh"):
        samples = replay(args.dataset, "test", fresh=part == "fresh")
        images = [ev.render_multi(sample.strokes) for sample in samples]
        target_boxes = [sample.row["boxes"] for sample in samples]
        gt, _, _ = score_view(model, samples, target_boxes, settings, oracle=True)
        print(part, "ground_truth", {g: gt["review"][g]["line_exact"] for g in TARGETS}, flush=True)
        yolo_boxes = ev.select_boxes(ev.detect(detector, images, conf=.55, iou=.75, end2end=False), .55)
        # Degenerate detector outputs cannot seed glyph assignment. Keep those lines in the denominator.
        yolo_boxes = [[box for box in row if box[2] > box[0] and box[3] > box[1]] for row in yolo_boxes]
        predicted, _, _ = score_view(model, samples, yolo_boxes, settings)
        print(part, "yolo", {g: predicted["review"][g]["line_exact"] for g in TARGETS}, flush=True)
        report["sets"][part] = {"images": len(samples), "cases": Counter(s.row["case"] for s in samples),
                                "ground_truth": gt, "yolo": predicted, "acceptance": acceptance(gt, predicted)}
        write_report(args.output / "automatic_glyph_assignment_report.json", report)


if __name__ == "__main__":
    main()
