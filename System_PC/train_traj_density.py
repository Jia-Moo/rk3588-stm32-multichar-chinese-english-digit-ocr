"""TrajOnly：冒烟、密度增强试训、全量微调与冻结评估。"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from torch.utils.tensorboard import SummaryWriter

from train_traj_only import TrajOnlyDataset, TrajOnlyModel
from traj_density import BATCH_SIZES, BUCKETS, MAX_POINTS, SEED, choose_views, insert_points, make_features

PC = Path(__file__).resolve().parent
WEB = PC.parent / "handwriting_lab"
sys.path.insert(0, str(WEB))
from preprocessing import limit_traj_only_points

GROUPS = [("raw", 1, 0)] + [(f"{factor}x_{kind}", factor, profile)
                            for factor in (2, 4, 8) for profile, kind in ((1, "even"), (2, "uneven"))]
GROUPS += [("long_even", 0, 1), ("long_uneven", 0, 2)]
LONG_GROUPS = [name for name, factor, _ in GROUPS if factor in (4, 8, 0)]
HARD_GROUPS = [name for name, factor, _ in GROUPS if factor in (4, 8)]
EFFECTIVE_BATCH = 128
STOP = False


def stop_requested(*_):
    global STOP
    STOP = True


def pause_requested(output):
    return STOP or (output / "STOP").exists()


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def atomic_save(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def data_metadata(dataset):
    lengths, labels = [], []
    for name in dataset.seq_files:
        with np.load(Path(dataset.seq_dir) / dataset.split / name) as shard:
            lengths.append(shard["lengths"])
            labels.append(shard["labels"])
    return tuple(np.delete(np.concatenate(parts), dataset._extra_seq) for parts in (lengths, labels))


class DensityDataset(TrajOnlyDataset):
    def augmented_sample(self, key):
        index, target, profile, epoch = key
        xy, flags, length, label = self.read_sample(index)
        xy = xy[:length].astype(np.float32) / 256 / 127 * 2 - 1
        flags = flags[:length]
        if profile:
            rng = np.random.default_rng([SEED, epoch, index])
            xy, flags = insert_points(xy, flags, target, profile, rng)
        return xy, flags, label

    def __getitem__(self, key):
        xy, flags, label = self.augmented_sample(key)
        return make_features(xy, flags), label


class DensityBatches(Sampler):
    def __init__(self, dataset, lengths, indices, sample_views=None):
        self.dataset = dataset
        self.lengths = lengths
        self.indices = indices
        self.sample_views = sample_views or choose_views
        self.epoch = self.offset = 0

    def __iter__(self):
        order = np.random.default_rng([SEED, self.epoch]).permutation(len(self.dataset.shard_ranges))
        cursor = 0
        for shard in order:
            start, end = self.dataset.shard_ranges[shard]
            lo, hi = np.searchsorted(self.indices, [start, end])
            indices = self.indices[lo:hi]
            rng = np.random.default_rng([SEED, self.epoch, int(shard)])
            profiles, targets = self.sample_views(self.lengths[indices].astype(int), rng)
            buckets = np.searchsorted(BUCKETS, targets)
            batches = []
            for bucket, size in enumerate(BATCH_SIZES):
                rows = rng.permutation(np.flatnonzero(buckets == bucket))
                batches.extend(rows[i:i + size] for i in range(0, len(rows), size))
            for batch_index in rng.permutation(len(batches)):
                cursor += 1
                if cursor > self.offset:
                    yield [(int(indices[i]), int(targets[i]), int(profiles[i]), self.epoch)
                           for i in batches[batch_index]]


def collate(batch):
    lengths = torch.tensor([len(features) for features, _ in batch])
    values = torch.zeros((len(batch), int(lengths.max()), 8))
    for index, (features, _) in enumerate(batch):
        values[index, :len(features)] = torch.from_numpy(features)
    mask = torch.arange(values.shape[1])[None, :] < lengths[:, None]
    return values, mask, torch.tensor([label for _, label in batch])


def model_from(checkpoint):
    args = checkpoint["args"]
    model = TrajOnlyModel(checkpoint["num_classes"], args["seq_d_model"], args["seq_nhead"],
                          args["seq_layers"], args["fusion_dim"], args["dropout"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.encoder.encoder.use_nested_tensor = False
    return model.cuda()


def evaluation_indices(dataset, labels, sizes):
    # 当前缓存只在处理完整 POT 文件后落分片，因此以整片切分。
    rng = np.random.default_rng(SEED)
    dev_shards = set(rng.choice(len(dataset.shard_ranges), 8, replace=False))
    chinese = np.array([len(c) == 1 and 0x3400 <= ord(c) <= 0x9fff
                        for c in dataset.label_map["id_to_char"]])
    splits = []
    for use_dev, size in zip((True, False), sizes):
        ranges = [np.arange(start, end) for i, (start, end) in enumerate(dataset.shard_ranges)
                  if (i in dev_shards) == use_dev]
        positions = np.concatenate(ranges)
        eligible = positions[chinese[labels[positions]]]
        splits.append(np.sort(rng.choice(eligible, size, replace=False)))
    return splits


def evaluation_key(index, length, factor, profile, seed=20261106):
    if factor is None:
        target = MAX_POINTS
    elif factor:
        target = min(MAX_POINTS, factor * length)
    else:
        # 长点组的范围固定，约每八条有一条正好 768 点。
        target = MAX_POINTS if index % 8 == 0 else 512 + index % 256
        target = max(target, length)
    return int(index), int(target), profile, seed


def guard(features):
    if len(features) <= 96:
        return features
    mask = np.ones(len(features), dtype=bool)
    adjusted, keep = limit_traj_only_points(features, mask, len(features))
    return adjusted[keep]


@torch.inference_mode()
def evaluate(model, dataset, lengths, indices, use_guard=False, should_pause=None,
             groups=GROUPS, seed=20261106, include_hits=False):
    model.eval()
    scores = {}
    for name, factor, profile in groups:
        keys = [evaluation_key(i, int(lengths[i]), factor, profile, seed) for i in indices]
        # 按分片顺序读一次，随后才按长度排序，避免重复解压。
        examples = []
        for i, key in enumerate(keys):
            if should_pause and i % 32 == 0 and should_pause():
                return None
            features, label = dataset[key]
            examples.append((guard(features) if use_guard else features, label))
        buckets = defaultdict(list)
        for row, (features, label) in enumerate(examples):
            buckets[int(np.searchsorted(BUCKETS, len(features)))].append(row)
        correct1 = correct5 = 0
        correct = np.zeros(len(examples), dtype=bool) if include_hits else None
        for bucket, rows in buckets.items():
            size = BATCH_SIZES[bucket]
            for i in range(0, len(rows), size):
                if should_pause and should_pause():
                    return None
                batch_rows = rows[i:i + size]
                x, mask, labels = collate([examples[row] for row in batch_rows])
                predicted = model(x.cuda(), mask.cuda()).topk(5, dim=1).indices.cpu()
                hit = predicted == labels[:, None]
                correct1 += int(hit[:, 0].sum())
                correct5 += int(hit.any(dim=1).sum())
                if correct is not None:
                    correct[batch_rows] = hit[:, 0].numpy()
        scores[name] = {"n": len(examples), "top1": 100 * correct1 / len(examples),
                        "top5": 100 * correct5 / len(examples)}
        if correct is not None:
            scores[name]["correct"] = correct
    return scores


def top1(scores, group):
    return scores[group]["top1"]


def selection_score(scores, old):
    if top1(scores, "raw") < top1(old, "raw") - 1:
        return -1., top1(scores, "raw")
    return min(top1(scores, g) for g in LONG_GROUPS), top1(scores, "raw")


def pilot_passes(scores, old):
    return (top1(scores, "raw") >= top1(old, "raw") - 2
            and min(top1(scores, g) for g in HARD_GROUPS)
            >= min(top1(old, g) for g in HARD_GROUPS) + 15)


def full_passes(scores, old, guarded):
    return (top1(scores, "raw") >= top1(old, "raw") - 1
            and all(top1(scores, g) >= top1(guarded, g) - 1 for g in LONG_GROUPS))


def log_epoch(writer, record):
    epoch = record["epoch"]
    writer.add_scalar("train/loss", record["loss"], epoch)
    writer.add_scalar("train/seconds", record["seconds"], epoch)
    for group, metrics in record["metrics"].items():
        writer.add_scalar(f"validation/top1/{group}", metrics["top1"], epoch)
        writer.add_scalar(f"validation/top5/{group}", metrics["top5"], epoch)


def train_stage(stage, args, training, lengths, indices, model, source, valid, old,
                *, sample_views=None, validate=None, score_candidate=None, epoch_offset=None):
    directory = args.output / stage
    directory.mkdir(exist_ok=True)
    last = directory / "last.pth"
    best = directory / "best.pth"
    next_best = directory / "best.next.pth"
    epochs = args.pilot_epochs if stage == "pilot" else args.full_epochs
    batches = DensityBatches(training, lengths, indices, sample_views)
    validate = validate or evaluate
    score_candidate = score_candidate or selection_score
    if epoch_offset is None:
        epoch_offset = 100 if stage == "full" else 0
    # 迭代器在恢复时会重新创建，独立的随机流避免它改变模型的随机状态。
    loader = DataLoader(training, batch_sampler=batches, collate_fn=collate,
                        num_workers=args.workers, pin_memory=True,
                        generator=torch.Generator().manual_seed(SEED),
                        persistent_workers=args.workers > 0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.05, betas=(.9, .95))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=.1, reduction="sum")
    state = {"epoch": 0, "cursor": 0, "seen": 0, "updates": 0, "stale": 0, "history": [],
             "best_score": (-math.inf, -math.inf), "best_metrics": None,
             "pending": 0, "epoch_seen": 0, "epoch_loss": 0., "epoch_seconds": 0.}
    if last.exists():
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        state.update(checkpoint["state"])
        torch.set_rng_state(checkpoint["cpu_rng"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        gradients = checkpoint.get("gradients", {})
        for name, param in model.named_parameters():
            if name in gradients:
                param.grad = gradients[name].to(param.device)
        del checkpoint
    if next_best.exists():
        pending_best = torch.load(next_best, map_location="cpu", weights_only=True)
        if pending_best["selected_epoch"] == state.get("best_epoch"):
            next_best.replace(best)
        else:
            next_best.unlink()
        del pending_best

    clock = time.perf_counter()

    def record_time():
        nonlocal clock
        now = time.perf_counter()
        state["epoch_seconds"] += now - clock
        clock = now

    def save():
        gradients = {name: param.grad for name, param in model.named_parameters()
                     if param.grad is not None}
        atomic_save(last, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "state": state, "cpu_rng": torch.get_rng_state(),
                           "cuda_rng": torch.cuda.get_rng_state(), "gradients": gradients})

    def pause():
        record_time()
        save()
        atomic_json(args.output / "status.json", {
            "stage": "paused", "phase": stage, "completed_epochs": state["epoch"],
            "batches_in_epoch": state["cursor"], "pending_examples": state["pending"],
            "updates": state["updates"], "seen": state["seen"], "early_stop_stale": state["stale"],
        })
        print(f"{stage} 已保存并暂停，已提交 {state['updates']} 个优化步，"
              f"保留 {state['pending']} 个样本的累积梯度。", flush=True)

    def update(writer):
        for param in model.parameters():
            if param.grad is not None:
                param.grad.div_(state["pending"])
        torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        warm = max(1, int(.05 * len(indices)))
        progress = min(1., state["seen"] / (epochs * len(indices)))
        rate = args.lr * min(1., max(.1, state["seen"] / warm)) * (.2 + .8 * (1 + math.cos(math.pi * progress)) / 2)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        state["updates"] += 1
        state["pending"] = 0
        step = state["updates"]
        if step % args.checkpoint_every == 0:
            record_time()
            save()
        if step % 50 == 0:
            writer.add_scalar("train/epoch_running_loss", state["epoch_loss"] / state["epoch_seen"], step)
            writer.add_scalar("train/learning_rate", rate, step)
            writer.add_scalar("train/samples_seen", state["seen"], step)
        if step % 500 == 0:
            print(stage, "epoch", state["epoch"] + 1, "updates", step, "seen", state["seen"], flush=True)

    board = args.output / "tensorboard" / stage
    with (SummaryWriter(str(board / "steps"), purge_step=state["updates"] + 1) as steps,
          SummaryWriter(str(board / "epochs"), purge_step=0) as epochs_writer):
        if state["history"]:
            atomic_json(directory / "metrics.json", state["history"])
        for record in state["history"]:
            log_epoch(epochs_writer, record)
        while state["epoch"] < epochs and state["stale"] < 2:
            if pause_requested(args.output):
                return pause()
            epoch = state["epoch"]
            batches.epoch = epoch + epoch_offset
            batches.offset = state["cursor"]
            model.train()
            if state["pending"] >= EFFECTIVE_BATCH:
                update(steps)

            for x, mask, label in loader:
                if pause_requested(args.output):
                    return pause()
                x = x.cuda(non_blocking=True)
                mask = mask.cuda(non_blocking=True)
                label = label.cuda(non_blocking=True)
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = loss_fn(model(x, mask), label)
                if not torch.isfinite(loss) and not pause_requested(args.output):
                    del loss
                    print(f"{stage} epoch {epoch + 1} batch {state['cursor'] + 1}: "
                          "非有限损失，使用 FP32 重算当前批次。", flush=True)
                    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                        loss = loss_fn(model(x, mask), label)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"{stage} FP32 重算仍出现非有限损失，"
                                           "保留最后一个可用检查点。")
                if pause_requested(args.output):
                    # 前向尚未提交。恢复随机流后，重开时可原样重算这一批。
                    torch.set_rng_state(cpu_rng)
                    torch.cuda.set_rng_state(cuda_rng)
                    return pause()
                loss.backward()
                state["pending"] += len(label)
                state["epoch_seen"] += len(label)
                state["epoch_loss"] += loss.item()
                state["seen"] += len(label)
                state["cursor"] += 1
                if pause_requested(args.output):
                    return pause()
                if state["pending"] >= EFFECTIVE_BATCH:
                    update(steps)
                    if pause_requested(args.output):
                        return pause()
            if pause_requested(args.output):
                return pause()
            if state["pending"]:
                update(steps)
            if pause_requested(args.output):
                return pause()
            record_time()
            save()
            metrics = validate(model, *valid, should_pause=lambda: pause_requested(args.output))
            if metrics is None:
                return pause()
            score = score_candidate(metrics, old)
            # 试训资格阈值为 2 个百分点，保证不漏掉已达门槛的候选。
            if stage == "pilot":
                score = (int(pilot_passes(metrics, old)), min(top1(metrics, g) for g in HARD_GROUPS),
                         top1(metrics, "raw"))
            improved = tuple(score) > tuple(state["best_score"])
            if improved:
                state.update(best_score=score, best_metrics=metrics, best_epoch=epoch + 1, stale=0)
                atomic_save(next_best, {"model": model.state_dict(), "model_type": "traj_only",
                                        "num_classes": source["num_classes"], "args": source["args"],
                                        "label_map": source["label_map"], "selected_epoch": epoch + 1})
            else:
                state["stale"] += 1
            record_time()
            record = {"epoch": epoch + 1, "metrics": metrics,
                      "loss": state["epoch_loss"] / max(1, state["epoch_seen"]),
                      "seconds": round(state["epoch_seconds"], 1)}
            state["history"].append(record)
            state.update(epoch=epoch + 1, cursor=0, epoch_seen=0, epoch_loss=0., epoch_seconds=0.)
            save()
            if improved:
                next_best.replace(best)
            atomic_json(directory / "metrics.json", state["history"])
            log_epoch(epochs_writer, record)
            print(stage, "epoch", epoch + 1, json.dumps(record, ensure_ascii=False), flush=True)
        if pause_requested(args.output):
            return pause()
    return state["best_metrics"]


def smoke(model, dataset, lengths):
    index = int(np.flatnonzero((lengths >= 30) & (lengths <= 64))[0])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    model.train()
    for target, profile, batch in ((64, 1, 12), (384, 1, 12), (768, 2, 12)):
        x, mask, y = collate([dataset[index, target, profile, i] for i in range(batch)])
        if x.shape[1] != target or not (mask.sum(1) == target).all():
            raise RuntimeError(f"冒烟样本未达到 {target} 点")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = torch.nn.functional.cross_entropy(model(x.cuda(), mask.cuda()), y.cuda())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        optimizer.step()
        print("smoke", target, "points", batch, "samples", "loss", round(loss.item(), 4),
              "peak_MiB", round(torch.cuda.max_memory_allocated() / 2**20), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PC / "model_data_traj_density_v1")
    parser.add_argument("--seq-dir", type=Path, default=PC / "olhwdb_seq_768")
    parser.add_argument("--source", type=Path, default=WEB / "models/traj_only.pth")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pilot-size", type=int, default=200000)
    parser.add_argument("--pilot-epochs", type=int, default=2)
    parser.add_argument("--full-epochs", type=int, default=6)
    parser.add_argument("--dev-size", type=int, default=3000)
    parser.add_argument("--final-size", type=int, default=6000)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--train-only", action="store_true", help="完成训练后保存退出，暂不跑最终验收")
    parser.add_argument("--checkpoint-every", type=int, default=50,
                        help="意外中断恢复存档的优化步间隔，设为 1 可每步存档（默认 50）")
    parser.epilog = "随时按 Ctrl+C 或在输出目录放一个名为 STOP 的文件以保存暂停。恢复前移走 STOP，再运行原命令。"
    args = parser.parse_args()
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every 必须大于 0")
    if (args.output / "STOP").exists():
        parser.error("检测到 STOP 文件。恢复前请移走该文件。")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("此训练需要支持 BF16 的 CUDA GPU。")
    signal.signal(signal.SIGINT, stop_requested)
    signal.signal(signal.SIGTERM, stop_requested)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, stop_requested)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    source = torch.load(args.source, map_location="cpu", weights_only=True, mmap=True)
    label_map = args.seq_dir / "label_map.json"
    if source["label_map"] != json.loads(label_map.read_text(encoding="utf-8")):
        raise ValueError("训练集标签与现有 TrajOnly 权重不一致。")
    train = DensityDataset(str(args.seq_dir), label_map, "train", max_cache=1, extra_seq_positions=[3347663])
    lengths, labels = data_metadata(train)
    if args.smoke_only or not (args.output / "config.json").exists():
        smoke(model_from(source), train, lengths)
    if args.smoke_only or pause_requested(args.output):
        return

    settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in {"train_only", "checkpoint_every"}}
    with args.source.open("rb") as stream:
        settings.update(seed=SEED, source_sha256=hashlib.file_digest(stream, "sha256").hexdigest())
    config_path = args.output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != settings:
        raise ValueError("当前输出目录已有不同训练配置，请使用新的输出目录。")
    atomic_json(config_path, settings)
    test = DensityDataset(str(args.seq_dir), label_map, "test", max_cache=1)
    test_lengths, test_labels = data_metadata(test)
    dev, final = evaluation_indices(test, test_labels, (args.dev_size, args.final_size))
    atomic_json(args.output / "evaluation_indices.json", {"dev": dev.tolist(), "final": final.tolist()})
    valid = test, test_lengths, dev
    reference = args.output / "dev_old.json"
    if reference.exists():
        old = json.loads(reference.read_text(encoding="utf-8"))
    else:
        old = evaluate(model_from(source), *valid, should_pause=lambda: pause_requested(args.output))
        if old is None:
            return
        atomic_json(reference, old)
    if pause_requested(args.output):
        return
    all_indices = np.arange(len(train))
    mandatory = np.unique(labels, return_index=True)[1]
    rng = np.random.default_rng(SEED)
    selected = rng.choice(np.setdiff1d(all_indices, mandatory, assume_unique=True),
                          args.pilot_size - len(mandatory), replace=False)
    pilot = np.sort(np.r_[mandatory, selected])
    state = args.output / "status.json"
    atomic_json(state, {"stage": "pilot", "samples": len(pilot)})
    pilot_metrics = train_stage("pilot", args, train, lengths, pilot, model_from(source), source, valid, old)
    if pilot_metrics is None:
        return
    if not pilot_passes(pilot_metrics, old):
        atomic_json(state, {"stage": "pilot_failed", "metrics": pilot_metrics})
        return

    atomic_json(state, {"stage": "full", "samples": len(all_indices)})
    pilot_checkpoint = torch.load(args.output / "pilot/best.pth", map_location="cpu", weights_only=True)
    full_metrics = train_stage("full", args, train, lengths, all_indices,
                               model_from(pilot_checkpoint), source, valid, old)
    if full_metrics is None:
        return

    if args.train_only or pause_requested(args.output):
        atomic_json(state, {"stage": "training_complete_paused", "final_evaluation": "pending"})
        return
    atomic_json(state, {"stage": "final_evaluation"})
    final_set = test, test_lengths, final
    def should_pause():
        if not pause_requested(args.output):
            return False
        atomic_json(state, {"stage": "training_complete_paused", "final_evaluation": "pending"})
        return True

    old_model = model_from(source)
    raw = evaluate(old_model, *final_set, should_pause=should_pause)
    if raw is None:
        return
    guarded = evaluate(old_model, *final_set, use_guard=True, should_pause=should_pause)
    if guarded is None:
        return
    del old_model
    candidate = torch.load(args.output / "full/best.pth", map_location="cpu", weights_only=True)
    new = evaluate(model_from(candidate), *final_set, should_pause=should_pause)
    if new is None or should_pause():
        return
    passed = full_passes(new, raw, guarded)
    atomic_json(args.output / "final_report.json", {"passed": passed, "old_raw": raw, "old_guarded": guarded, "new": new})
    if passed:
        candidate["density_release"] = "direct_768"
        atomic_save(args.output / "traj_only_density_v1.pth", candidate)
    atomic_json(state, {"stage": "ready_for_web_check" if passed else "final_failed"})


if __name__ == "__main__":
    main()
