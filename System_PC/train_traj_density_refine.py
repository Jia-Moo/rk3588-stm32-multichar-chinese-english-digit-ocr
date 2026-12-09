"""从已上线的 TrajOnly 继续微调，重点验证恰好 768 点的快慢不均轨迹。"""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import signal

import numpy as np
import torch

import train_traj_density as td
from preprocessing import trajectory_features

TARGET = "exact_768_uneven"
GROUPS = (("raw", 1, 0), ("exact_768_even", None, 1), (TARGET, None, 2),
          *(group for group in td.GROUPS if group[1] in (4, 8)))
CONTROLS = tuple(name for name, _, _ in GROUPS if name != TARGET)
MIN_GAIN = .5
MAX_DROP = 1.
TARGET_SHARE = .1
SPLIT_SEED = 20261107
DEV_SEED = 20261108
FINAL_SEED = 20261109


class WebEvaluationDataset(td.DensityDataset):
    def __getitem__(self, key):
        xy, flags, label = self.augmented_sample(key)
        strokes = np.split((xy + 1) / 2, np.flatnonzero(flags & 2)[1:])
        strokes = [[{"x": float(x), "y": float(y)} for x, y in stroke] for stroke in strokes]
        features, mask, count = trajectory_features(strokes)
        if count != len(xy) or (key[1] == td.MAX_POINTS and count != td.MAX_POINTS):
            raise ValueError(f"点数与验收目标不一致，轨迹编号 {key[0]}，收到 {count} 点。")
        return features[mask], label


def targeted_views(lengths, rng):
    profiles, targets = td.choose_views(lengths, rng)
    exact = rng.random(len(lengths)) < TARGET_SHARE
    profiles[exact], targets[exact] = 2, td.MAX_POINTS
    return profiles, targets


def movable_indices(dataset, indices):
    eligible = set()
    for index in np.sort(indices):
        xy, flags, length, _ = dataset.read_sample(int(index))
        within_stroke = (flags[1:length] & 2) == 0
        moving = (xy[1:length] != xy[:length - 1]).any(axis=1)
        if np.any(within_stroke & moving):
            eligible.add(int(index))
    return eligible


def split(dataset, labels, prior, size):
    bounds = np.asarray([end for _, end in dataset.shard_ranges])
    dev_shards = np.unique(np.searchsorted(bounds, prior["dev"], side="right"))
    other_shards = [np.arange(start, end) for shard, (start, end) in enumerate(dataset.shard_ranges)
                    if shard not in dev_shards]
    eligible = np.setdiff1d(np.concatenate(other_shards), prior["final"], assume_unique=True)
    chinese = np.array([len(char) == 1 and 0x3400 <= ord(char) <= 0x9fff
                        for char in dataset.label_map["id_to_char"]])
    eligible = eligible[chinese[labels[eligible]]]
    pool = np.random.default_rng(SPLIT_SEED).choice(eligible, size + 256, replace=False)
    can_grow = movable_indices(dataset, pool)
    final = sorted([int(index) for index in pool if index in can_grow][:size])
    can_grow = movable_indices(dataset, prior["dev"])
    dev = [index for index in prior["dev"] if index in can_grow]
    if len(final) != size or not dev:
        raise ValueError("可补到 768 点的验收样本数量不足。")
    return {"dev": dev, "final": final}


def delta(candidate, baseline, group):
    return td.top1(candidate, group) - td.top1(baseline, group)


def selection_score(candidate, baseline):
    smallest_control = min(delta(candidate, baseline, name) for name in CONTROLS)
    return int(smallest_control >= -MAX_DROP), td.top1(candidate, TARGET), smallest_control


def paired_gain(candidate, baseline, indices, bounds):
    differences = candidate.astype(np.int8) - baseline.astype(np.int8)
    shards = np.searchsorted(bounds, indices, side="right")
    _, clusters = np.unique(shards, return_inverse=True)
    totals = np.bincount(clusters, weights=differences)
    counts = np.bincount(clusters)
    # 同一数据分片的结果成组重抽样，保留组内相关性。
    draws = np.random.default_rng(FINAL_SEED).integers(len(counts), size=(20000, len(counts)))
    gains = 100 * totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        "candidate_only": int((differences > 0).sum()),
        "baseline_only": int((differences < 0).sum()),
        "shards": len(counts),
        "lower_95_one_sided_pp": float(np.percentile(gains, 5)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=td.PC / "model_data_traj_density_v2")
    parser.add_argument("--prior", type=Path, default=td.PC / "model_data_traj_density_v1")
    parser.add_argument("--source", type=Path, default=td.WEB / "models/traj_only_density_v1.pth")
    parser.add_argument("--seq-dir", type=Path, default=td.PC / "olhwdb_seq_768")
    parser.add_argument("--full-epochs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    args = parser.parse_args()
    if min(args.full_epochs, args.checkpoint_every) < 1:
        parser.error("轮数和存档间隔必须大于 0。")
    if td.pause_requested(args.output):
        parser.error("恢复前请移走输出目录中的 STOP 文件。")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("此训练需要支持 BF16 的 CUDA GPU。")
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), td.stop_requested)
    torch.manual_seed(td.SEED)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    source = torch.load(args.source, map_location="cpu", weights_only=True, mmap=True)
    with args.source.open("rb") as stream:
        source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    previous_check = json.loads((args.prior / "web_check.json").read_text(encoding="utf-8"))
    label_map = args.seq_dir / "label_map.json"
    if (previous_check.get("passed") is not True or previous_check["sha256"] != source_sha256
            or source.get("density_release") != "direct_768"
            or source["label_map"] != json.loads(label_map.read_text(encoding="utf-8"))):
        raise ValueError("起始权重必须与已验收的 v1 和训练集类别表一致。")
    config = {key: str(value.resolve()) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key != "checkpoint_every"}
    config.update(source_sha256=source_sha256, target_share=TARGET_SHARE,
                  minimum_gain_pp=MIN_GAIN, maximum_control_drop_pp=MAX_DROP,
                  split_seed=SPLIT_SEED, dev_seed=DEV_SEED, final_seed=FINAL_SEED)
    config_path = args.output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("输出目录中的配置与本次运行不一致。")
    td.atomic_json(config_path, config)
    test = WebEvaluationDataset(str(args.seq_dir), label_map, "test", max_cache=1)
    test_lengths, labels = td.data_metadata(test)
    manifest = args.output / "evaluation_indices.json"
    if manifest.exists():
        chosen = json.loads(manifest.read_text(encoding="utf-8"))
    else:
        prior = json.loads((args.prior / "evaluation_indices.json").read_text(encoding="utf-8"))
        chosen = split(test, labels, prior, 12000)
        td.atomic_json(manifest, chosen)
    pause = partial(td.pause_requested, args.output)
    status = args.output / "status.json"
    validate = partial(td.evaluate, groups=GROUPS, seed=DEV_SEED)
    baseline_path = args.output / "dev_baseline.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    else:
        td.atomic_json(status, {"stage": "dev_baseline", "samples": len(chosen["dev"])})
        baseline = validate(td.model_from(source), test, test_lengths, chosen["dev"], should_pause=pause)
        if baseline is None:
            return
        td.atomic_json(baseline_path, baseline)
        print("dev_baseline", json.dumps(baseline), flush=True)
    train = td.DensityDataset(str(args.seq_dir), label_map, "train", max_cache=1,
                              extra_seq_positions=[3347663])
    lengths, _ = td.data_metadata(train)
    td.atomic_json(status, {"stage": "full", "samples": len(train), "planned_epochs": args.full_epochs})
    best = td.train_stage("full", args, train, lengths, np.arange(len(train)), td.model_from(source),
                          source, (test, test_lengths, chosen["dev"]), baseline, sample_views=targeted_views,
                          validate=validate, score_candidate=selection_score, epoch_offset=200)
    if best is None:
        return
    td.atomic_json(status, {"stage": "final_evaluation", "samples": len(chosen["final"])})
    final = partial(td.evaluate, dataset=test, lengths=test_lengths, indices=chosen["final"],
                    groups=GROUPS, seed=FINAL_SEED, include_hits=True, should_pause=pause)
    current = final(td.model_from(source))
    if current is None:
        return
    candidate = torch.load(args.output / "full/best.pth", map_location="cpu", weights_only=True)
    new = final(td.model_from(candidate))
    if new is None or pause():
        return
    bounds = [end for _, end in test.shard_ranges]
    paired = paired_gain(new[TARGET]["correct"], current[TARGET]["correct"], chosen["final"], bounds)
    changes = {name: delta(new, current, name) for name, _, _ in GROUPS}
    checks = {
        "target_gain": changes[TARGET] >= MIN_GAIN - 1e-10,
        "target_lower_bound_positive": paired["lower_95_one_sided_pp"] > 0,
        "controls": all(changes[name] >= -MAX_DROP - 1e-10 for name in CONTROLS),
    }
    for scores in (current, new):
        for group in scores.values():
            del group["correct"]
    passed = all(checks.values())
    report = {"passed": passed, "checks": checks, "selected_epoch": candidate["selected_epoch"],
              "source_sha256": source_sha256, "target": TARGET, "delta_pp": changes,
              "paired_target": paired, "current": current, "candidate": new}
    td.atomic_json(args.output / "final_report.json", report)
    if passed:
        candidate["density_release"] = "direct_768"
        td.atomic_save(args.output / "traj_only_density_v2.pth", candidate)
    td.atomic_json(status, {"stage": "ready_for_web_check" if passed else "final_failed"})
    print("final_report", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
