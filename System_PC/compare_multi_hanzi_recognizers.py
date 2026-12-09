"""冻结同一批点迹与字框，比较四种识字模型的检测器和分字方案。"""
import argparse
from dataclasses import dataclass, replace
import gc
from pathlib import Path

import numpy as np
import torch

import benchmark_glyph_assignment as bench
from compare_web_yolo_detectors import NEW_SEED_OFFSET, REPORT as DETECTOR_REPORT, WEB_MODELS
from evaluate_bridge_cut import accepted, candidates, digest, load_json
from train_bridge_cut import DATA, OUT
from engine import MODEL_SPECS, crop_and_align
from preprocessing import render_assigned_glyph, render_multi, strokes_in_box, trajectory_features
from vendor.bridge_cut_model import BridgeNet
from vendor.glyph_assignment import AssignmentSettings

MODELS = ("resnet18", "vit", "swin", "strokeformer")
DETECTORS = {"old": "web", "dense": "dense_validated_settings"}
REPORT = DETECTOR_REPORT.with_name("multi_hanzi_recognizer_comparison_report.json")


@dataclass
class Inputs:
    images: list
    glyphs: list
    slots: list


def recover_cohorts(previous):
    excluded = set()
    for offset in range(NEW_SEED_OFFSET + 1):
        seed = bench.FRESH_SEED + offset
        samples = bench.replay(DATA, "test", fresh=True, fresh_seed=seed, additional_excluded=excluded)
        sources = {tuple(source) for sample in samples for source in sample.row["source"]}
        if not excluded.isdisjoint(sources):
            raise ValueError("重建样本出现跨批次来源重合。")
        if offset == 0:
            by_name = {sample.row["name"]: sample for sample in samples}
            replay = [replace(by_name[row["sample"]], strokes=row["strokes"])
                      for row in previous["browser_replay"]["capture"]]
            del by_name
        if offset < NEW_SEED_OFFSET:
            excluded.update(sources)
            del samples
    expected = previous["independent"]
    if (seed, len(samples), len(sources), len(excluded)) != (
            expected["seed"], expected["samples"], expected["distinct_source_glyphs"], expected["prior_source_glyphs_excluded"]):
        raise ValueError("独立集来源与上一轮报告不一致。")
    return {"browser_replay": replay, "independent": samples}


def fixed_boxes(samples, rows):
    for sample, row in zip(samples, rows, strict=True):
        if (sample.row["name"] != row["name"] or sample.row["text"] != row["expected"]
                or not np.array_equal(sample.row["boxes"], row["truth_boxes"])):
            raise ValueError("冻结字框与点迹顺序不一致。")
    return [row["boxes"] for row in rows]


def assigned_glyphs(samples, boxes, trajectory_model, bridge, settings, threshold):
    proposals, _ = candidates(bridge, samples, boxes, trajectory_model.device)
    options, _ = bench.geometry_options(samples, boxes, settings, learned=accepted(proposals, threshold))
    scores = bench.classify(trajectory_model, samples, [[option.glyphs for option in line] for line in options])
    selected = bench.rerank(options, scores, settings)
    text = bench.join_predictions([row[index] for row, index in zip(scores, selected, strict=True)])
    return [row[index].glyphs for row, index in zip(options, selected, strict=True)], text


def prepare_inputs(samples, boxes, isolated=None):
    images, glyphs, slots = [], [], []
    for i, (sample, row) in enumerate(zip(samples, boxes, strict=True)):
        line = []
        if isolated is None:
            image = render_multi(sample.strokes)
        for j, box in enumerate(row):
            if isolated is None:
                glyph = strokes_in_box(sample.strokes, box, image.shape)
                ink = image
            else:
                glyph = isolated[i][j]
                if not glyph:
                    line.append(-1)
                    continue
                ink = render_assigned_glyph(glyph)
            line.append(len(images))
            images.append(crop_and_align(ink, box))
            glyphs.append(glyph)
        slots.append(line)
    return Inputs(images, glyphs, slots)


@torch.inference_mode()
def recognize(model, inputs):
    results = ["□"] * len(inputs.images)
    dual = model.model_type == "strokeformer"
    indices = [i for i in range(len(inputs.images)) if not dual or inputs.glyphs[i]]
    batch_size = 16 if model.model_type == "vit" else 32
    for start in range(0, len(indices), batch_size):
        rows = indices[start:start + batch_size]
        image = torch.from_numpy(np.stack([inputs.images[i] for i in rows])).to(model.device)
        image = image[:, None].float() / 255.
        if dual:
            features, masks, _ = zip(*(trajectory_features(inputs.glyphs[i]) for i in rows), strict=True)
            logits = model.model(image, torch.from_numpy(np.stack(features)).to(model.device),
                                 torch.from_numpy(np.stack(masks)).to(model.device))
        else:
            logits = model.model(image)
        for i, cls in zip(rows, logits.argmax(dim=1).tolist(), strict=True):
            results[i] = model.id_to_char.get(cls, f"ID:{cls}")
    return ["".join(results[i] if i >= 0 else "□" for i in line) for line in inputs.slots]


def summarize(samples, predictions):
    targets = [sample.row["text"] for sample in samples]
    comparisons = (("box_only", "old_crop", "dense_crop"), ("bridge_old", "old_crop", "old_bridge"),
                   ("bridge_dense", "dense_crop", "dense_bridge"), ("full_change", "old_crop", "dense_bridge"))
    paired = {}
    for name, before, after in comparisons:
        old = [text == target for text, target in zip(predictions[before], targets, strict=True)]
        new = [text == target for text, target in zip(predictions[after], targets, strict=True)]
        paired[name] = {"newly_correct": sum(b and not a for a, b in zip(old, new, strict=True)),
                        "newly_wrong": sum(a and not b for a, b in zip(old, new, strict=True)),
                        "difference_pp": 100 * (sum(new) - sum(old)) / len(samples)}
    return {"scores": {key: bench.text_scores(samples, texts) for key, texts in predictions.items()},
            "paired": paired, "predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    bench.ev.cv2.setNumThreads(1)
    previous = load_json(DETECTOR_REPORT)
    paths = {name: WEB_MODELS / MODEL_SPECS[name]["file"] for name in MODELS}
    label_map = WEB_MODELS / "label_map.json"
    bridge_path = WEB_MODELS / "traj_bridge_cut_v1.pt"
    traj_path = WEB_MODELS / "traj_only_density_v2.pth"
    hashes = {path.name: digest(path) for path in (*paths.values(), label_map, bridge_path, traj_path,
                                                  WEB_MODELS / "yolo_hanzi.pt", WEB_MODELS / "yolo_hanzi_dense.pt")}
    expected = previous["weights_sha256"]
    if (hashes["yolo_hanzi_dense.pt"] != expected["last.pt"]
            or any(hashes[path.name] != expected[path.name] for path in (
                label_map, bridge_path, traj_path, WEB_MODELS / "yolo_hanzi.pt"))):
        raise ValueError("冻结检测和分字权重与上一轮对照不一致。")
    threshold = previous["bridge_threshold"]
    config = load_json(OUT / "test_report.json")
    settings = AssignmentSettings(**{**config["conservative_settings"], "split": config["selected"]["penalty"]})
    report = {"weights_sha256": hashes, "bridge_threshold": threshold, "independent_seed": previous["independent"]["seed"],
              "detectors": {key: previous["methods"][method] for key, method in DETECTORS.items()},
              "bridge_images": "仅渲染该字归属笔迹，保持原画布、字框、裁切与对齐",
              "bridge_split": "两套固定字框各复用 0.96 分字和 TrajOnly v2 复核结果",
              "models": {}}
    if args.output.exists():
        saved = load_json(args.output)
        if any(saved.get(key) != value for key, value in report.items() if key != "models"):
            raise ValueError("无法续跑配置不同的旧报告。")
        report = saved
        if all(name in report["models"] for name in MODELS):
            return

    cohorts = recover_cohorts(previous)
    trajectory_model = bench.ev.HanziRecognizer(str(traj_path), str(label_map))
    bridge = BridgeNet().to(trajectory_model.device).eval()
    bridge.load_state_dict(torch.load(bridge_path, map_location="cpu", weights_only=True)["model"])
    prepared = {}
    report["cohorts"] = {}
    for group, samples in cohorts.items():
        data = prepared[group] = {}
        report["cohorts"][group] = {"samples": len(samples), "rows": [
            {key: sample.row[key] for key in ("name", "case", "text")} for sample in samples], "bridge_reproduction": {}}
        for key, method in DETECTORS.items():
            reference = previous[group]["methods"][method]["rows"]
            boxes = fixed_boxes(samples, reference)
            glyphs, text = assigned_glyphs(samples, boxes, trajectory_model, bridge, settings, threshold)
            identical = sum(line == row["text"] for line, row in zip(text, reference, strict=True))
            report["cohorts"][group]["bridge_reproduction"][key] = identical
            data[f"{key}_crop"] = prepare_inputs(samples, boxes)
            data[f"{key}_bridge"] = prepare_inputs(samples, boxes, glyphs)
            print(group, key, len(samples), "bridge reproduction", identical, flush=True)
    del bridge, trajectory_model
    torch.cuda.empty_cache()

    for name, path in paths.items():
        if name in report["models"]:
            continue
        model = bench.ev.HanziRecognizer(str(path), str(label_map))
        if not model.is_loaded() or model.model_type != name:
            raise ValueError(f"网页识字权重加载失败 {name}")
        result = {}
        for group, variants in prepared.items():
            predictions = {}
            for key, inputs in variants.items():
                predictions[key] = recognize(model, inputs)
                print(name, group, key, bench.text_scores(cohorts[group], predictions[key])["all"], flush=True)
            result[group] = summarize(cohorts[group], predictions)
        report["models"][name] = result
        bench.write_report(args.output, report)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
