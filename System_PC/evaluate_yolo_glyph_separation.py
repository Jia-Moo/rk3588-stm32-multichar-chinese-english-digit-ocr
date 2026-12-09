"""在固定测试集上比较标注框裁切与合成时的逐字点迹。"""
import argparse
import hashlib
import json
from pathlib import Path

import evaluate_yolo_dense as ev
from synthesize_yolo_dense import HARD_CASES, HEIGHT, PC, WIDTH, character_pool, make_line

TARGETS = ("overlap_multi", "connected_short")


def replay(dataset):
    manifest = json.loads((dataset / "dataset_manifest.json").read_text(encoding="utf-8"))
    settings = manifest["settings"]
    if tuple(settings["cases"]) != HARD_CASES or settings["canvas"] != [WIDTH, HEIGHT]:
        raise ValueError("此对照需要原扩量实验的固定测试集。")
    excluded = set()
    for previous in settings["exclude_evaluation"]:
        for part in ("val", "test"):
            with (Path(previous) / f"{part}.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    excluded.update(map(tuple, json.loads(line)["source"]))
    rng = ev.np.random.default_rng([settings["seed"], 2, 3])
    pool = character_pool(Path(settings["source"]), "test", manifest["source_shards"]["test"],
                          rng, 240, excluded=excluded)
    count = settings["counts"]["test"]
    plan = ev.np.repeat(HARD_CASES, [count * weight // 9 for weight in (2, 2, 2, 1, 1, 1)])
    rng.shuffle(plan)
    records, images, mixed, separate = [], [], [], []
    with (dataset / "test.jsonl").open(encoding="utf-8") as stream:
        for index, (case, line) in enumerate(zip(plan, stream, strict=True)):
            row = json.loads(line)
            for _ in range(100):
                generated = make_line(pool, str(case), rng, training=False, include_glyphs=case in TARGETS)
                if generated is not None:
                    break
            if generated is None:
                raise ValueError(f"样本 {index} 无法按原配置回放。")
            image, _, info, strokes = generated
            archived = row.pop("strokes")
            replayed = [ev.np.round(stroke, 3).tolist() for stroke in strokes]
            if (row["name"] != f"{index:06d}" or archived != replayed
                    or any(row[key] != json.loads(json.dumps(info[key])) for key in
                           ("case", "text", "boxes", "source", "bridges", "bridge_lengths_px"))):
                raise ValueError(f"样本 {index} 与原测试数据不一致。")
            if case not in TARGETS:
                continue
            images.append(image)
            records.append(row)
            mixed.append([[{"x": x / (WIDTH - 1), "y": y / (HEIGHT - 1)} for x, y in stroke]
                          for stroke in archived])
            # 与 strokes_in_box 一致，两个坐标轴使用同一个比例，避免拉伸字形。
            scale = max(WIDTH - 1, HEIGHT - 1)
            separate.append([
                [[{"x": x / scale, "y": y / scale} for x, y in ev.np.round(stroke, 3).tolist()]
                 for stroke in glyph] for glyph in info["glyph_strokes"]
            ])
    if any(sum(row["case"] == case for row in records) != 800 for case in TARGETS):
        raise ValueError("两个目标组各应包含 800 张原测试图。")
    return records, images, mixed, separate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PC / "yolo_hanzi_dense_ablation_dataset")
    parser.add_argument("--output", type=Path,
                        default=PC / "model_data_yolo_dense_ablation/glyph_separation_report.json")
    args = parser.parse_args()
    ev.cv2.setNumThreads(1)
    ev.torch.set_num_threads(4)
    records, images, mixed, separate = replay(args.dataset)
    print(f"已逐条核对原测试集，保留 {len(records)} 张交叠和短连笔样本。", flush=True)
    model_path = ev.WEB / "models/traj_only_density_v2.pth"
    with model_path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    model = ev.HanziRecognizer(str(model_path), str(ev.WEB / "models/label_map.json"))
    boxes = [row["boxes"] for row in records]
    crop_text, separate_text = [], []
    crop = ev.recognize(model, records, images, mixed, boxes, decoded_lines=crop_text)
    clean = ev.recognize(model, records, images, mixed, boxes, separate_glyphs=separate,
                         decoded_lines=separate_text)
    paired = {}
    for group in ("all", *TARGETS):
        matches = [(before == row["text"], after == row["text"])
                   for row, before, after in zip(records, crop_text, separate_text, strict=True)
                   if group in ev.groups(row)]
        paired[group] = {
            "n": len(matches),
            "crop_correct": sum(before for before, _ in matches),
            "separate_correct": sum(after for _, after in matches),
            "wrong_to_right": sum(not before and after for before, after in matches),
            "right_to_wrong": sum(before and not after for before, after in matches),
            "delta_line_exact_pp": clean[group]["line_exact"] - crop[group]["line_exact"],
        }
    report = {"weights": str(model_path), "sha256": checksum, "source": str(args.dataset.resolve()),
              "replayed_samples_checked": 3600, "box_crop": crop, "separate_original_glyphs": clean, "paired": paired}
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(args.output)
    print(json.dumps(report["paired"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
