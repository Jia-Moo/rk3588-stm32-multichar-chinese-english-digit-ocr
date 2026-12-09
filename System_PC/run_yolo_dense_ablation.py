"""同一起点和更新预算下，对照现有与扩量的密集汉字数据。"""
import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path

PC = Path(__file__).resolve().parent
BATCH = 32
UPDATES = 3750
LEARNING_RATE = .00015
INFERENCE = {"conf": .55, "iou": .75, "end2end": False}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, contents):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(contents, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def train_arm(directory, source, training, evaluation, images):
    from ultralytics import YOLO

    directory.mkdir(parents=True, exist_ok=True)
    batches, remainder = divmod(images, BATCH)
    epochs, uneven = divmod(UPDATES, batches)
    if remainder or uneven or not epochs:
        raise ValueError("训练集大小必须与固定更新预算整除。")
    audit = directory / "updates.json"
    last = directory / "train/weights/last.pt"
    if audit.exists() and read_json(audit)["optimizer_updates"] == UPDATES and last.is_file():
        return last
    data = directory / "data.yaml"
    data.write_text(
        f"path: {json.dumps(str(evaluation.resolve()), ensure_ascii=False)}\n"
        f"train: {json.dumps(str((training / 'images/train').resolve()), ensure_ascii=False)}\n"
        f"val: {json.dumps(str((evaluation / 'images/val').resolve()), ensure_ascii=False)}\n"
        "names:\n  0: hanzi\n", encoding="utf-8")
    completed = 0
    optimizer = None

    def count_step(*_):
        nonlocal completed
        completed += 1

    def prepare(trainer):
        nonlocal completed, optimizer
        if len(trainer.train_loader) != batches or trainer.accumulate != 1 or trainer.epochs != epochs:
            raise RuntimeError("实际数据加载或更新计划与对照配置不符。")
        completed = trainer.start_epoch * batches
        if trainer.ema.updates != completed:
            raise RuntimeError("检查点的更新计数与恢复轮次不符。")
        optimizer = trainer.optimizer
        optimizer.register_step_post_hook(count_step)
        print(f"{directory.name}: {images} images, {batches} batches/epoch, "
              f"{epochs} epochs, {completed}/{UPDATES} restored updates", flush=True)

    def check_batch(trainer):
        if trainer.optimizer is not optimizer or trainer.accumulate != 1:
            raise RuntimeError("优化器或批次大小发生变化，无法继续公平对照。")
        # Ultralytics 默认按轮调整双头损失权重。此处两组始终使用相同权重。
        criterion = getattr(trainer.model, "criterion", None)
        if criterion is not None and hasattr(criterion, "o2m"):
            criterion.o2m, criterion.o2o = .8, .2

    def record(trainer):
        if (completed != (trainer.epoch + 1) * batches or trainer.ema.updates != completed
                or any(abs(group["lr"] - LEARNING_RATE) > 1e-10 for group in optimizer.param_groups)):
            raise RuntimeError("更新步数或实际学习率与预设不一致。")
        write_json(audit, {"images": images, "batches_per_epoch": batches, "epochs_completed": trainer.epoch + 1,
                           "optimizer_updates": completed, "learning_rate": LEARNING_RATE})
        print(f"{directory.name}: {completed}/{UPDATES} optimizer updates", flush=True)

    resume = last.exists()
    model = YOLO(str(last if resume else source))
    model.add_callback("on_pretrain_routine_end", prepare)
    model.add_callback("on_train_batch_start", check_batch)
    model.add_callback("on_model_save", record)
    if resume:
        model.train(resume=True, device=0)
    else:
        model.train(
            data=str(data.resolve()), project=str(directory.resolve()), name="train", exist_ok=True,
            device=0, imgsz=640, rect=True, batch=BATCH, nbs=BATCH, workers=4, epochs=epochs,
            patience=0, optimizer="AdamW", lr0=LEARNING_RATE, lrf=1., warmup_epochs=0,
            amp=False, val=False, seed=107, deterministic=False, close_mosaic=0,
            mosaic=0., mixup=0., copy_paste=0., fliplr=0., flipud=0., hsv_h=0., hsv_s=0., hsv_v=0.,
            translate=0., scale=0., erasing=0., plots=False,
        )
    if not last.is_file() or not audit.is_file() or read_json(audit)["optimizer_updates"] != UPDATES:
        raise RuntimeError(f"{directory.name} 未完成固定更新预算。")
    return last


def verify_sources(dataset, previous_datasets):
    manifest = read_json(dataset / "dataset_manifest.json")
    if manifest["settings"]["counts"]["train"] != 60000:
        raise ValueError("扩量组必须有 60,000 张训练图。")

    def rows(root, part):
        with (root / f"{part}.jsonl").open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]

    def sources(records):
        return {tuple(source) for row in records for source in row["source"]}

    train = rows(dataset, "train")
    old = rows(previous_datasets[-1], "train")
    val, test = rows(dataset, "val"), rows(dataset, "test")
    seen = set().union(*(sources(rows(root, part)) for root in previous_datasets for part in ("val", "test")))
    if sources(val) & sources(test) or (sources(val) | sources(test)) & seen:
        raise ValueError("新验证或测试与前几轮评估的原始点迹重复。")
    for row in train + val + test:
        case = row["case"]
        if case == "overlap_multi" and not (len(row["boxes"]) >= 3 and row["ink_contacts"] >= 2
                                            and max(row["ink_gaps_px"]) < 0):
            raise ValueError("交叠组出现不满足条件的样本。")
        if case == "tight_separate" and not (not row["bridges"] and not row["ink_contacts"]
                                             and all(1 <= gap <= 5 for gap in row["ink_gaps_px"])):
            raise ValueError("紧贴组出现粘连或间距过大的样本。")
        if case == "connected_short" and not (row["bridges"] and max(row["bridge_lengths_px"]) <= 45):
            raise ValueError("短连笔组出现不满足条件的样本。")
    expected = {"overlap_multi": 24000, "tight_separate": 15000, "connected_short": 15000,
                "regular": 2000, "connected_mid": 2000, "connected_far": 2000}
    counts = Counter(row["case"] for row in train)
    if counts != expected or len(old) != 12000 or len(test) != 3600:
        raise ValueError("训练或测试集数量与对照配置不符。")
    return {"training_cases": counts, "train_source_trajectories": len(sources(train)),
            "control_source_trajectories": len(sources(old)), "train_source_shards": len(manifest["source_shards"]["train"]),
            "validation_images": len(val), "test_images": len(test),
            "excluded_previous_evaluation_trajectories": len(seen)}


def compare(dataset, output, weights, provenance):
    import evaluate_yolo_dense as ev

    ev.torch.set_num_threads(4)
    ev.cv2.setNumThreads(1)
    records, images, trajectories = ev.read_examples(dataset, "test")
    predictions, detection = {}, {}
    for name, path in weights.items():
        boxes = ev.detect(path, images, **INFERENCE)
        predictions[name] = ev.select_boxes(boxes, INFERENCE["conf"])
        detection[name] = ev.detection_metrics(records, predictions[name])
        print("detection", name, json.dumps(detection[name]), flush=True)
    predictions["oracle_boxes"] = [row["boxes"] for row in records]
    recognition = {}
    for name, checkpoint in (("swin", "hanzi_swin.pth"), ("traj_only", "traj_only_density_v2.pth")):
        models = ev.WEB / "models"
        recognizer = ev.HanziRecognizer(str(models / checkpoint), str(models / "label_map.json"))
        recognition[name] = {}
        for key, boxes in predictions.items():
            recognition[name][key] = ev.recognize(recognizer, records, images, trajectories, boxes)
            print("recognition", name, key, json.dumps(recognition[name][key]), flush=True)
        del recognizer
    report = {"iou_threshold": ev.IOU, "inference": INFERENCE,
              "weights": {name: {"path": str(path.resolve()), "sha256": sha256(path)} for name, path in weights.items()},
              "optimizer_updates": {name: read_json(output / name / "updates.json") for name in ("control", "expanded")},
              "provenance": provenance, "detection": detection, "recognition": recognition}
    write_json(output / "test_report.json", report)
    ev.comparison_preview(output / "box_comparison.png", records, images, predictions["control"], predictions["expanded"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PC / "yolo_hanzi_dense_ablation_dataset")
    parser.add_argument("--output", type=Path, default=PC / "model_data_yolo_dense_ablation")
    args = parser.parse_args()
    previous = (PC / "yolo_hanzi_dense_dataset", PC / "yolo_hanzi_dense_spacing_dataset")
    source = PC / "model_data_yolo_dense_spacing/yolo_hanzi_dense.pt"
    provenance = verify_sources(args.dataset, previous)
    config = {"source_sha256": sha256(source), "dataset": str(args.dataset.resolve()),
              "control": str(previous[-1].resolve()), "batch": BATCH, "updates": UPDATES,
              "learning_rate": LEARNING_RATE, "inference": INFERENCE}
    args.output.mkdir(parents=True, exist_ok=True)
    settings = args.output / "experiment.json"
    if settings.exists() and read_json(settings) != config:
        raise ValueError("现有实验目录的训练配置不一致。")
    write_json(settings, config)
    write_json(args.output / "dataset_check.json", provenance)
    print("dataset", json.dumps(provenance), flush=True)
    config_dir = args.output / ".ultralytics"
    config_dir.mkdir(exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch
    from ultralytics import settings

    if not torch.cuda.is_available():
        raise RuntimeError("训练需要 CUDA。")
    settings.update({"tensorboard": True, "sync": False})
    weights = {"start": source}
    for name, data, images in (("control", previous[-1], 12000), ("expanded", args.dataset, 60000)):
        weights[name] = train_arm(args.output / name, source, data, args.dataset, images)
        gc.collect()
        torch.cuda.empty_cache()
    compare(args.dataset, args.output, weights, provenance)


if __name__ == "__main__":
    main()
