"""仅用验证集降低小模型误切，冻结选择后在新点迹上复测。"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import os
from pathlib import Path
import time

import numpy as np
import torch

import benchmark_glyph_assignment as bench
from vendor.bridge_cut_model import BridgeNet
from evaluate_bridge_cut import candidates, digest, load_json
from vendor.glyph_assignment import AssignmentSettings, Span, arc_positions, assemble, prepare_strokes, separate_glyphs
from refine_glyph_cuts import OVERLAP, SHORT, evaluate, fixed_boxes, summary
from train_bridge_cut import DATA, DETECTOR, OUT


@dataclass(frozen=True)
class Policy:
    mode: str
    threshold: float


def supplement(base, proposals, strokes, boxes):
    """在保守规则未切的整笔上，每行最多补一刀，保留其他笔段。"""
    by_stroke = defaultdict(list)
    for span in base.spans:
        by_stroke[span.stroke].append(span)
    for stroke, a, b, lo, hi, _ in sorted(proposals, key=lambda cut: cut[-1], reverse=True):
        spans = by_stroke[stroke]
        if len(spans) != 1:
            continue
        span = spans[0]
        if span.neighbor >= 0 or span.owner not in (a, b) or not span.start + 4 <= lo < hi <= span.end - 4:
            continue
        parts = (Span(stroke, span.start, lo, a), Span(stroke, lo, hi, a, b), Span(stroke, hi, span.end, b))
        updated = tuple(part for original in base.spans for part in (parts if original == span else (original,)))
        paths = prepare_strokes(strokes, bench.SHAPE)
        glyphs = assemble(updated, paths, [arc_positions(path) for path in paths], boxes, bench.SHAPE)
        return replace(base, spans=updated, glyphs=glyphs)
    return base


def choices(sample, boxes, baseline, row, settings, policies):
    cache = {}
    result = []
    for policy in policies:
        allowed = tuple((key[0], *cut) for key, cut in row.items() if cut[-1] >= policy.threshold)
        key = (policy.mode, allowed)
        if key not in cache:
            if policy.mode == "supplement":
                cache[key] = [supplement(baseline, allowed, sample.strokes, boxes)]
            else:
                by_stroke = defaultdict(list)
                for stroke, *cut in allowed:
                    by_stroke[stroke].append(cut)
                cache[key] = separate_glyphs(sample.strokes, boxes, bench.SHAPE, settings, learned=by_stroke)
        result.append(cache[key])
    return result


def score_policies(model, samples, boxes, strict, rows, settings, policies, *, detailed=False):
    texts = {policy: [] for policy in policies}
    totals = {policy: Counter() for policy in policies}
    assignments = {policy: [] for policy in policies}
    for start in range(0, len(samples), 40):
        stop = min(start + 40, len(samples))
        options = [choices(samples[i], boxes[i], strict["assignments"][i], rows[i], settings, policies)
                   for i in range(start, stop)]
        combined = [[strict["assignments"][i].glyphs, *(item.glyphs for method in variants for item in method)]
                    for i, variants in enumerate(options, start)]
        outputs = bench.classify(model, samples[start:stop], combined, primed=strict["inference"][start:stop])
        for i, (variants, outputs_for_line) in enumerate(zip(options, outputs, strict=True), start):
            sample, row = samples[i], boxes[i]
            case = sample.row["case"]
            if not detailed and case == SHORT:
                mapping, _ = bench.detection_mapping(row, sample.row["boxes"])
                tolerance = max(3., .05 * float(np.median([b[3] - b[1] for b in sample.row["boxes"]])))
            offset = 1
            for policy, variant in zip(policies, variants, strict=True):
                inference = outputs_for_line[offset:offset + len(variant)]
                offset += len(variant)
                selected = bench.rerank([variant], [inference], settings)[0] if len(variant) > 1 else 0
                chosen = variant[selected]
                texts[policy].append("".join(value[0] for value in inference[selected]))
                if detailed:
                    assignments[policy].append(chosen)
                elif case == OVERLAP:
                    totals[policy]["false_cut_line"] += bool(chosen.cuts)
                elif case == SHORT:
                    counts, _ = bench.ownership(sample, chosen, mapping, tolerance)
                    totals[policy].update({key: counts[key] for key in ("matched_cuts", "true_cuts", "predicted_cuts")})
        if stop % 400 == 0 or stop == len(samples):
            print("scored", stop, "of", len(samples), "lines for", len(policies), "policies", flush=True)
    result = {}
    for policy in policies:
        text = bench.text_scores(samples, texts[policy])
        if detailed:
            segments, examples = bench.geometry_scores(samples, boxes, assignments[policy], texts[policy])
            result[policy] = {"review": text, "review_segments": segments, "examples": examples}
        else:
            counts = totals[policy]
            result[policy] = {"short_line_exact": text[SHORT]["line_exact"],
                              "short_cut_f1": 2 * counts["matched_cuts"] / (counts["true_cuts"] + counts["predicted_cuts"]),
                              "overlap_false_cut_lines": counts["false_cut_line"],
                              "overlap_line_exact": text[OVERLAP]["line_exact"],
                              "all_line_exact": text["all"]["line_exact"]}
    return result


def tune(recognizer, model, device, strict_settings, previous, learned_settings):
    samples = bench.replay(DATA, "val")
    boxes = fixed_boxes(DETECTOR, samples)
    baseline, strict = evaluate(recognizer, samples, boxes, strict_settings)
    rows, seconds = candidates(model, samples, boxes, device)
    grid = (previous, *(Policy("threshold", p) for p in (.50, .60, .70, .78, .85, .90, .94, .96, .98, .99, .995, .999)),
            *(Policy("supplement", p) for p in (.85, .94, .98, .995, .999)))
    results = score_policies(recognizer, samples, boxes, strict, rows, learned_settings, grid)
    cap = baseline["review_segments"][OVERLAP]["false_cut_line"]
    short_floor = results[previous]["short_line_exact"] - 1.
    f1_floor = results[previous]["short_cut_f1"] - .03
    safe = [p for p in grid if results[p]["overlap_false_cut_lines"] <= cap]
    if not safe:
        raise RuntimeError("验证集没有找到误切不高于保守规则的候选。")
    retained = [p for p in safe if results[p]["short_line_exact"] >= short_floor and results[p]["short_cut_f1"] >= f1_floor]
    if retained:
        selected = min(retained, key=lambda p: (results[p]["overlap_false_cut_lines"],
                                                -results[p]["short_line_exact"], -results[p]["short_cut_f1"]))
    else:
        selected = max(safe, key=lambda p: (results[p]["short_line_exact"], results[p]["short_cut_f1"],
                                            -results[p]["overlap_false_cut_lines"]))
    return {"samples": len(samples), "conservative": summary(baseline), "candidate_seconds": seconds,
            "targets": {"overlap_false_cut_cap": cap, "short_exact_floor": short_floor, "short_cut_f1_floor": f1_floor},
            "retained_both_short_targets": bool(retained), "selected": vars(selected),
            "trials": [{**vars(policy), **row} for policy, row in results.items()]}


def new_samples():
    excluded = set()
    for offset in range(6):
        seed = bench.FRESH_SEED + offset
        samples = bench.replay(DATA, "test", fresh=True, fresh_seed=seed, additional_excluded=excluded)
        sources = {tuple(source) for sample in samples for source in sample.row["source"]}
        if not sources.isdisjoint(excluded):
            raise RuntimeError("新样本复用了此前测试的源点迹。")
        if offset < 5:
            excluded.update(sources)
            del samples
    return samples, {"seed": seed, "samples": len(samples), "distinct_source_glyphs": len(sources),
                     "excluded_prior_source_glyphs": len(excluded)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(DETECTOR.parents[3] / ".ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    torch.set_num_threads(4)
    bench.ev.cv2.setNumThreads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    previous_report = load_json(args.output / "test_report.json")
    strict_settings = AssignmentSettings(**previous_report["conservative_settings"])
    previous = Policy("threshold", previous_report["selected"]["threshold"])
    learned_settings = replace(strict_settings, split=previous_report["selected"]["penalty"])
    weight = args.output / "best.pt"
    frozen = bench.ev.WEB / "models/traj_only_density_v2.pth"
    labels = bench.ev.WEB / "models/label_map.json"
    hashes = {path.name: digest(path) for path in (weight, frozen, DETECTOR, labels)}
    if hashes != previous_report["model"]["weights_sha256"]:
        raise RuntimeError("发现权重变动，无法复用上一轮离线对照。")
    model = BridgeNet().to(device).eval()
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True)["model"])
    recognizer = bench.ev.HanziRecognizer(str(frozen), str(labels))
    output = args.output / "false_cut_gate_report.json"
    if output.exists():
        report = load_json(output)
        if report["weights_sha256"] != hashes:
            raise RuntimeError("本次冻结评估的权重不一致。")
        if "confirmation" in report:
            return
    else:
        validation = tune(recognizer, model, device, strict_settings, previous, learned_settings)
        report = {"weights_sha256": hashes, "validation": validation}
        bench.write_report(output, report)
        for row in validation["trials"]:
            print("validation", row, flush=True)
    selected = Policy(**report["validation"]["selected"])
    print("locked", selected, flush=True)
    samples, cohort = new_samples()
    boxes = fixed_boxes(DETECTOR, samples)
    baseline, strict = evaluate(recognizer, samples, boxes, strict_settings)
    rows, seconds = candidates(model, samples, boxes, device)
    start = time.perf_counter()
    results = score_policies(recognizer, samples, boxes, strict, rows, learned_settings, (previous, selected), detailed=True)
    report["confirmation"] = {**cohort, "candidate_seconds": seconds, "paired_scoring_seconds": time.perf_counter() - start,
                              "conservative": baseline, "previous_model": results[previous], "selected": results[selected]}
    bench.write_report(output, report)
    for name, view in (("conservative", baseline), ("previous", results[previous]), ("selected", results[selected])):
        print("confirmation", name, summary(view), view["review"]["all"]["line_exact"], flush=True)


if __name__ == "__main__":
    main()
