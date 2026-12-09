"""逐行审计跨字连笔并对比冻结的切点规则。"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import json
import os

import numpy as np

import benchmark_glyph_assignment as bench
from vendor.glyph_assignment import AssignmentSettings, arc_positions, assemble, interpolate, prepare_strokes

OUT = bench.PC / "model_data_yolo_dense_ablation"
DATA = bench.PC / "yolo_hanzi_dense_ablation_dataset"
SHORT, OVERLAP = "connected_short", "overlap_multi"
NEW_SEED = bench.FRESH_SEED + 2


def associate(sample, assignment, mapping):
    """先匹配同一笔和相邻字，再单独统计端点是否准确。"""
    truth = [s for s in sample.truth if s.neighbor >= 0]
    predicted = [(i, s) for i, s in enumerate(assignment.spans) if s.neighbor >= 0]
    candidates = []
    for i, t in enumerate(truth):
        for j, p in predicted:
            if (p.stroke, mapping[p.owner], mapping[p.neighbor]) == (t.stroke, t.owner, t.neighbor):
                candidates.append((abs(p.start - t.start) + abs(p.end - t.end), i, j))
    used_truth, used_prediction, pairs = set(), set(), []
    for _, i, j in sorted(candidates):
        if i not in used_truth and j not in used_prediction:
            used_truth.add(i)
            used_prediction.add(j)
            pairs.append((j, truth[i]))
    return pairs, [t for i, t in enumerate(truth) if i not in used_truth], len(predicted) - len(pairs)


def repair(sample, boxes, assignment, pairs, missing, mapping):
    """真值只用于因果对照，分别修复漏掉的跨字连接和已找到的切点。"""
    points = prepare_strokes(sample.strokes, bench.SHAPE)
    arcs = [arc_positions(path) for path in points]
    spans = list(assignment.spans)
    endpoint_only = spans.copy()
    for index, true in pairs:
        before, cut, after = endpoint_only[index - 1:index + 2]
        if before.stroke == cut.stroke == after.stroke and before.start < true.start <= true.end < after.end:
            endpoint_only[index - 1:index + 2] = [replace(before, end=true.start),
                                                  replace(cut, start=true.start, end=true.end),
                                                  replace(after, start=true.end)]
    inverted = {true: index for index, true in enumerate(mapping) if true >= 0}
    replace_strokes = {}
    for index in {cut.stroke for cut in missing}:
        true_spans = [span for span in sample.truth if span.stroke == index]
        if all(span.owner in inverted and (span.neighbor < 0 or span.neighbor in inverted) for span in true_spans):
            replace_strokes[index] = [replace(span, owner=inverted[span.owner],
                                             neighbor=inverted.get(span.neighbor, -1)) for span in true_spans]
    missed_only = [span for span in spans if span.stroke not in replace_strokes]
    for pieces in replace_strokes.values():
        missed_only.extend(pieces)
    missed_only.sort(key=lambda span: (span.stroke, span.start))
    return [assemble(view, points, arcs, boxes, bench.SHAPE) for view in (endpoint_only, missed_only)]


def strict_rejection(sample, boxes, missing, mapping):
    inverse = {true: j for j, true in enumerate(mapping) if true >= 0}
    height = float(np.median([box[3] - box[1] for box in boxes])) if boxes else 0
    points = prepare_strokes(sample.strokes, bench.SHAPE)
    counts = Counter()
    for cut in missing:
        if cut.owner not in inverse or cut.neighbor not in inverse:
            counts["unmatched_yolo_boxes"] += 1
            continue
        path = points[cut.stroke]
        start, end = interpolate(path, arc_positions(path), [cut.start, cut.end])
        length = cut.end - cut.start
        delta = end - start
        counts["available_boxes"] += 1
        counts["too_short_for_strict"] += int(length < max(3., .085 * height))
        counts["insufficient_horizontal_advance"] += int((1 if cut.neighbor > cut.owner else -1) * delta[0] < 2.)
        counts["not_straight_enough"] += int(np.linalg.norm(delta) < .93 * length)
    return counts


def explain(model, samples, boxes, base, conservative):
    counts, groups = defaultdict(Counter), defaultdict(list)
    repairs, examples = [], []
    for i, (sample, row) in enumerate(zip(samples, boxes, strict=True)):
        if sample.row["case"] != SHORT:
            continue
        mapping, detector_error = bench.detection_mapping(row, sample.row["boxes"])
        old, new = [result["assignments"][i] for result in (base, conservative)]
        _, old_missing, old_false = associate(sample, old, mapping)
        pairs, new_missing, new_false = associate(sample, new, mapping)
        old_correct = base["text"][i] == sample.row["text"]
        new_correct = conservative["text"][i] == sample.row["text"]
        state = ("both_correct" if new_correct and old_correct else
                 "strict_gained" if new_correct else "strict_lost" if old_correct else "both_wrong")
        data = counts[state]
        data.update(lines=1, detector_error=detector_error,
                    strict_has_more_missing_links=len(new_missing) > len(old_missing),
                    base_missing_links=len(old_missing), strict_missing_links=len(new_missing),
                    base_unpaired_predicted_links=old_false, strict_unpaired_predicted_links=new_false)
        data.update(strict_rejection(sample, row, new_missing, mapping))
        groups[state].append(i)
        repairs.append((i, repair(sample, row, new, pairs, new_missing, mapping)))
        if state == "strict_lost" and len(examples) < 12:
            examples.append({"sample": sample.row["name"], "expected": sample.row["text"],
                             "base": base["text"][i], "strict": conservative["text"][i],
                             "base_missing": [asdict(s) for s in old_missing],
                             "strict_missing": [asdict(s) for s in new_missing]})
    matched = bench.classify(model, [samples[i] for i, _ in repairs], [views for _, views in repairs])
    by_index = {i: bench.join_predictions(views) for (i, _), views in zip(repairs, matched, strict=True)}
    for state, indices in groups.items():
        counts[state]["correct_after_endpoint_only_repair"] = sum(
            by_index[i][0] == samples[i].row["text"] for i in indices)
        counts[state]["correct_after_missing_stroke_repair"] = sum(
            by_index[i][1] == samples[i].row["text"] for i in indices)
    return {"paired_short_lines": counts, "examples": examples,
            "repair_note": "The missed-link repair restores full truth ownership only on missed-link strokes with matched boxes."}


def evaluate(model, samples, boxes, config):
    trace = {}
    view, _, _ = bench.score_view(model, samples, boxes, config, trace=trace)
    return view, trace


def summary(view):
    return {
        "short_line_exact": view["review"][SHORT]["line_exact"],
        "short_cut_f1": view["review_segments"][SHORT]["bridge_f1"],
        "overlap_false_cut_lines": view["review_segments"][OVERLAP]["false_cut_line"],
        "overlap_line_exact": view["review"][OVERLAP]["line_exact"],
    }


def fixed_boxes(detector, samples):
    images = [bench.ev.render_multi(sample.strokes) for sample in samples]
    raw = bench.ev.detect(detector, images, conf=.55, iou=.75, end2end=False)
    return [[box for box in line if box[2] > box[0] and box[3] > box[1]]
            for line in bench.ev.select_boxes(raw, .55)]


def local_turn(points, arc, positions, span=4.):
    before = interpolate(points, arc, np.maximum(0., positions - span))
    at = interpolate(points, arc, positions)
    after = interpolate(points, arc, np.minimum(arc[-1], positions + span))
    a, b = at - before, after - at
    cosine = (a * b).sum(axis=1) / np.maximum(1e-6, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return 1. - cosine


def endpoint_adjustment(sample, boxes, assignment, shrink, snap=False):
    """在同一跨字连接上只移动端点，不引入额外切口。"""
    if not assignment.cuts:
        return assignment
    points = prepare_strokes(sample.strokes, bench.SHAPE)
    arcs = [arc_positions(path) for path in points]
    spans = list(assignment.spans)
    for i, cut in enumerate(assignment.spans):
        if cut.neighbor < 0:
            continue
        before, after = spans[i - 1], spans[i + 1]
        delta = min(shrink, .21 * (cut.end - cut.start))
        start, end = cut.start + delta, cut.end - delta
        if snap:
            arc, xy = arcs[cut.stroke], points[cut.stroke]
            candidates = []
            for position, lo, hi in ((start, max(before.start + 3., cut.start - 3.), start + 4.),
                                     (end, end - 4., min(after.end - 3., cut.end + 3.))):
                options = np.unique(np.r_[position, arc[(arc >= lo) & (arc <= hi)]])
                scores = local_turn(xy, arc, options) - .07 * abs(options - position)
                candidates.append(float(options[np.argmax(scores)]))
            if candidates[1] - candidates[0] >= 2.:
                start, end = candidates
        if before.start < start < end < after.end:
            spans[i - 1:i + 2] = [replace(before, end=start), replace(cut, start=start, end=end),
                                    replace(after, start=end)]
    return replace(assignment, spans=tuple(spans), glyphs=assemble(spans, points, arcs, boxes, bench.SHAPE))


def compare_endpoints(model, samples, boxes, config):
    strict, trace = evaluate(model, samples, boxes, config)
    variants = {}
    adjusted = [[assignment, endpoint_adjustment(sample, row, assignment, 3.),
                 endpoint_adjustment(sample, row, assignment, 5.),
                 endpoint_adjustment(sample, row, assignment, 3., snap=True)]
                for sample, row, assignment in zip(samples, boxes, trace["assignments"], strict=True)]
    all_results = bench.classify(model, samples, [[a.glyphs for a in line] for line in adjusted])
    for index, name in enumerate(("shrink3", "shrink5", "near_turn"), 1):
        assignments = [line[index] for line in adjusted]
        texts = bench.join_predictions([line[index] for line in all_results])
        variants[name] = (assignments, texts)
    indices = []
    for options, scores in zip(adjusted, all_results, strict=True):
        review_options = (0, 1, 3)
        changed = [i for i in range(len(options[0].glyphs))
                   if any(options[j].glyphs[i] != options[0].glyphs[i] for j in review_options[1:])]
        if not changed:
            indices.append(0)
            continue
        values = [float(np.mean([scores[j][i][1] for i in changed])) for j in review_options]
        best = int(np.argmax(values))
        indices.append(review_options[best] if values[best] - values[0] >= .16 else 0)
    variants["review_local"] = (
        [line[index] for line, index in zip(adjusted, indices, strict=True)],
        bench.join_predictions([line[index] for line, index in zip(all_results, indices, strict=True)]))
    views = {"conservative": strict}
    for name, (assignments, texts) in variants.items():
        scores, examples = bench.geometry_scores(samples, boxes, assignments, texts)
        views[name] = {"review": bench.text_scores(samples, texts), "review_segments": scores,
                       "examples": examples}
    return views


def endpoint_study(model, detector, conservative):
    validation = bench.replay(DATA, "val")
    scores = compare_endpoints(model, validation, fixed_boxes(detector, validation), conservative)
    baseline = summary(scores["conservative"])
    scored = {name: summary(view) for name, view in scores.items()}
    for name, row in scored.items():
        print("validation endpoint", name, row, flush=True)
    selected = max((name for name in scored if name != "conservative"), key=lambda name: (
        scored[name]["short_line_exact"] >= baseline["short_line_exact"] - 1.,
        scored[name]["short_cut_f1"], scored[name]["short_line_exact"]))
    print("locked endpoint", selected, flush=True)
    del validation, scores
    first = bench.replay(DATA, "test", fresh=True)
    excluded = {tuple(source) for sample in first for source in sample.row["source"]}
    del first
    report = {"validation": scored, "selected": selected, "sets": {}}
    for name, seed in (("same_1500", bench.FRESH_SEED + 1), ("fresh_1500", NEW_SEED)):
        samples = bench.replay(DATA, "test", fresh=True, fresh_seed=seed, additional_excluded=excluded)
        views = compare_endpoints(model, samples, fixed_boxes(detector, samples), conservative)
        report["sets"][name] = {key: views[key] for key in ("conservative", selected)}
        print(name, selected, summary(views[selected]), flush=True)
        if name == "same_1500":
            excluded.update(tuple(source) for sample in samples for source in sample.row["source"])
        bench.write_report(OUT / "glyph_cut_endpoint_report.json", report)


def gated_rescue(samples, boxes, strict, anchored, threshold):
    assignments, texts = [], []
    changed_lines = 0
    for i in range(len(samples)):
        old, new = strict["assignments"][i], anchored["assignments"][i]
        affected = [j for j, (a, b) in enumerate(zip(old.glyphs, new.glyphs, strict=True)) if a != b]
        old_links = {(cut.stroke, cut.owner, cut.neighbor) for cut in old.cuts}
        new_links = {(cut.stroke, cut.owner, cut.neighbor) for cut in new.cuts}
        selected = strict
        # 只允许一个额外连接，保留已有连接，避免为一个字改动整行。
        if affected and len(affected) <= 3 and old_links <= new_links and len(new_links - old_links) == 1:
            gains = [anchored["inference"][i][j][1] - strict["inference"][i][j][1] for j in affected]
            if min(gains) >= -.45 and np.mean(gains) >= threshold:
                selected = anchored
                changed_lines += 1
        assignments.append(selected["assignments"][i])
        texts.append(selected["text"][i])
    metrics, examples = bench.geometry_scores(samples, boxes, assignments, texts)
    return {"review": bench.text_scores(samples, texts), "review_segments": metrics,
            "examples": examples, "accepted_rescue_lines": changed_lines}


def rescue_study(model, detector, conservative):
    previous = json.loads((OUT / "glyph_cut_anchored_report.json").read_text(encoding="utf-8"))
    anchored = AssignmentSettings(**previous["settings"]["refined"])
    validation = bench.replay(DATA, "val")
    boxes = fixed_boxes(detector, validation)
    strict, strict_trace = evaluate(model, validation, boxes, conservative)
    _, anchored_trace = evaluate(model, validation, boxes, anchored)
    baseline = summary(strict)
    trials = {}
    for threshold in (.12, .25, .45, .7):
        view = gated_rescue(validation, boxes, strict_trace, anchored_trace, threshold)
        trials[threshold] = {**summary(view), "accepted_rescue_lines": view["accepted_rescue_lines"]}
        print("validation rescue", threshold, trials[threshold], flush=True)
    def score(threshold):
        row = trials[threshold]
        return (row["overlap_false_cut_lines"] <= baseline["overlap_false_cut_lines"] + 20,
                row["short_line_exact"] >= baseline["short_line_exact"],
                row["short_cut_f1"], row["short_line_exact"])
    selected = max(trials, key=score)
    del validation, boxes, strict, strict_trace, anchored_trace
    print("locked rescue", selected, flush=True)
    report = {"validation": {"conservative": baseline, "trials": trials}, "threshold": selected, "sets": {}}
    prior = bench.replay(DATA, "test", fresh=True)
    excluded = {tuple(source) for sample in prior for source in sample.row["source"]}
    del prior
    for name, seed in (("same_1500", bench.FRESH_SEED + 1), ("fresh_1500", NEW_SEED),
                       ("rescue_confirmation", NEW_SEED + 1)):
        samples = bench.replay(DATA, "test", fresh=True, fresh_seed=seed, additional_excluded=excluded)
        if name != "fresh_1500":
            boxes = fixed_boxes(detector, samples)
            strict, strict_trace = evaluate(model, samples, boxes, conservative)
            _, anchored_trace = evaluate(model, samples, boxes, anchored)
            rescue = gated_rescue(samples, boxes, strict_trace, anchored_trace, selected)
            report["sets"][name] = {"conservative": strict, "rescue": rescue}
            print(name, "rescue", summary(rescue), flush=True)
            bench.write_report(OUT / "glyph_cut_rescue_report.json", report)
        excluded.update(tuple(source) for sample in samples for source in sample.row["source"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchored", action="store_true", help="评估两侧都有归属证据的补切规则")
    parser.add_argument("--endpoints", action="store_true", help="冻结保守拓扑，只细调切点")
    parser.add_argument("--rescue", action="store_true", help="只在受影响字的模型置信度明显提升时补切")
    args = parser.parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(OUT / ".ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    bench.ev.cv2.setNumThreads(1)
    bench.torch.set_num_threads(4)
    with (OUT / "glyph_assignment_conservative_confirmation.json").open(encoding="utf-8") as f:
        previous = json.load(f)
    configs = {key: AssignmentSettings(**previous["variants"][key]["settings"])
               for key in ("base", "conservative")}
    models = bench.ev.WEB / "models"
    model = bench.ev.HanziRecognizer(str(models / "traj_only_density_v2.pth"), str(models / "label_map.json"))
    detector = OUT / "expanded/train/weights/last.pt"
    if args.rescue:
        rescue_study(model, detector, configs["conservative"])
        return
    if args.endpoints:
        endpoint_study(model, detector, configs["conservative"])
        return
    # 先在原验证集选参数，保持旧确认集和新确认集只用于评分。
    validation = bench.replay(DATA, "val")
    boxes = fixed_boxes(detector, validation)
    if args.anchored:
        existing = json.loads((OUT / "glyph_cut_refinement_report.json").read_text(encoding="utf-8"))
        base_val = existing["validation"]["base"]
        target = existing["validation"]["conservative"]
        policy, splits = "anchored", (.06, .085, .11)
        report_name = "glyph_cut_anchored_report.json"
    else:
        base, _ = evaluate(model, validation, boxes, configs["base"])
        strict, _ = evaluate(model, validation, boxes, configs["conservative"])
        base_val, target = summary(base), summary(strict)
        policy, splits = "adaptive", (.085, .12, .15, .18)
        report_name = "glyph_cut_refinement_report.json"
    trials = {}
    for split in splits:
        config = replace(configs["base"], cut_policy=policy, split=split)
        view, _ = evaluate(model, validation, boxes, config)
        metrics = summary(view)
        print("validation", policy, split, metrics, flush=True)
        trials[split] = metrics
    def score(split):
        row = trials[split]
        return (row["short_line_exact"] >= target["short_line_exact"],
                row["overlap_false_cut_lines"] <= .25 * base_val["overlap_false_cut_lines"],
                row["short_cut_f1"], row["short_line_exact"])
    winner = max(trials, key=score)
    configs["refined"] = replace(configs["base"], cut_policy=policy, split=winner)
    report = {"validation": {"base": base_val, "conservative": target, "trials": trials},
              "settings": {name: asdict(config) for name, config in configs.items()}, "sets": {}}
    bench.write_report(OUT / report_name, report)
    del validation, boxes
    print("locked split", policy, winner, flush=True)

    first = bench.replay(DATA, "test", fresh=True)
    exclusions = {tuple(source) for sample in first for source in sample.row["source"]}
    del first
    old = bench.replay(DATA, "test", fresh=True, fresh_seed=bench.FRESH_SEED + 1, additional_excluded=exclusions)
    for name in ("same_1500", "fresh_1500"):
        if name == "same_1500":
            samples = old
        else:
            samples = bench.replay(DATA, "test", fresh=True, fresh_seed=NEW_SEED, additional_excluded=exclusions)
        boxes = fixed_boxes(detector, samples)
        results, trace = {}, {}
        for key, config in configs.items():
            results[key], trace[key] = evaluate(model, samples, boxes, config)
            print(name, key, summary(results[key]), flush=True)
        item = {"images": len(samples), "yolo": results}
        if name == "same_1500":
            item["diagnosis"] = explain(model, samples, boxes, trace["base"], trace["conservative"])
            exclusions.update(tuple(source) for sample in samples for source in sample.row["source"])
            del old
        report["sets"][name] = item
        bench.write_report(OUT / report_name, report)


if __name__ == "__main__":
    main()
