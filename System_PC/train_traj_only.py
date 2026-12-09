"""
纯轨迹汉字识别训练脚本 (Trajectory-Only)
输入: olhwdb_seq_768/*.npz (768×8 轨迹特征)
模型: Transformer Encoder + Linear Classifier → 7356 类
目标: 验证轨迹独立判别力, 补全消融实验
"""

import math, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os, sys, json, argparse, time, re, bisect, csv, signal, atexit
from glob import glob
from collections import OrderedDict
from datetime import datetime
from tqdm import tqdm


# ==================== TrajectoryEncoder (独立, 不依赖 train_strokeformer) ====================

class TrajectoryEncoder(nn.Module):
    """Transformer Encoder 处理 768×8 轨迹序列 → d_model 特征向量"""

    def __init__(self, input_dim=8, d_model=256, nhead=8, num_layers=4,
                 max_len=768, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation='gelu', batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask):
        B, L, _ = x.shape
        x = self.input_proj(x) + self.pos_embed[:, :L, :]
        x = self.encoder(x, src_key_padding_mask=~mask)
        x = self.norm(x)
        pooled = (x * mask.unsqueeze(-1).float()).sum(dim=1) / mask.sum(dim=1, keepdim=True).float().clamp(min=1)
        return pooled


def accuracy_count(output, target, topk=(1, 5)):
    with torch.no_grad():
        maxk = max(topk)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        return [correct[:k].reshape(-1).float().sum().item() for k in topk]


# ==================== 中断保存 ====================

_interrupted, _normal_exit = False, False
_interrupt_ctx = None


def _save_interrupt():
    global _interrupt_ctx
    if _normal_exit or _interrupt_ctx is None:
        return
    try:
        ctx = _interrupt_ctx
        ckpt = {
            'epoch': ctx['epoch'], 'batch': ctx['batch'],
            'sampler_epoch': ctx['sampler_epoch'],
            'model': ctx['model'].state_dict(),
            'optimizer': ctx['optimizer'].state_dict(),
            'scheduler': ctx['scheduler'].state_dict() if ctx['scheduler'] else None,
            'best_acc': ctx['best_acc'], 'no_improve': ctx['no_improve'],
            'num_classes': ctx['num_classes'],
            'label_map': ctx['label_map'], 'model_type': 'traj_only',
        }
        ipath = os.path.join(ctx['model_dir'], 'traj_interrupt.pth')
        torch.save(ckpt, ipath)
        print(f"\n[Interrupt] Saved: epoch={ctx['epoch']+1}, batch={ctx['batch']} → {ipath}")
        _interrupt_ctx = None  # 防 atexit 重复保存
    except Exception as e:
        print(f"\n[Interrupt] Save failed: {e}")


def _on_interrupt(signum, frame):
    global _interrupted
    _interrupted = True
    print("\n[Interrupt] Finishing current batch, then saving...")


# ==================== Dataset ====================

class TrajOnlyDataset(Dataset):
    """纯轨迹数据集: 只读 .npz shard, 跳过 extra_seq_positions"""

    def __init__(self, seq_dir, label_map_path, split='train',
                 max_cache=4, extra_seq_positions=None):
        self.seq_dir = seq_dir
        self.split = split

        idx_path = os.path.join(seq_dir, f'{split}_index.json')
        with open(idx_path, 'r') as f:
            seq_idx = json.load(f)
        self.seq_files = seq_idx['files']
        self.seq_cum = seq_idx['cum']
        self.seq_total = seq_idx['total']

        # 从 cum 反算每个 shard 的样本数 (不依赖 sizes 字段)
        self.shards = []
        prev = 0
        for c in self.seq_cum:
            self.shards.append(c - prev)
            prev = c

        with open(label_map_path, 'r', encoding='utf-8') as f:
            self.label_map = json.load(f)

        self._extra_seq = sorted(extra_seq_positions or [])
        self.length = self.seq_total - len(self._extra_seq)
        if self._extra_seq:
            print(f"  [{split}] skipping extra seq at: {self._extra_seq}")

        # 计算跳过 extra 后的 shard 边界
        self.shard_ranges = []
        start_seq = 0
        for end_seq in self.seq_cum:
            start_idx = start_seq - bisect.bisect_left(self._extra_seq, start_seq)
            end_idx = end_seq - bisect.bisect_left(self._extra_seq, end_seq)
            if end_idx > start_idx:
                self.shard_ranges.append((start_idx, end_idx))
            start_seq = end_seq

        self._cache = OrderedDict()
        self.max_cache = max_cache

    def _seq_pos(self, idx):
        s = idx
        for p in self._extra_seq:
            if s >= p:
                s += 1
        return s

    def _load_shard(self, sid):
        if sid in self._cache:
            self._cache.move_to_end(sid)
            return
        sf = os.path.join(self.seq_dir, self.split, self.seq_files[sid])
        with np.load(sf) as d:
            shard = {
                'xy': d['xy'].astype(np.uint16, copy=False),
                'flags': d['flags'].astype(np.uint8, copy=False),
                'lengths': d['lengths'].astype(np.uint16, copy=False),
                'labels': d['labels'].astype(np.int32, copy=False),
            }
        self._cache[sid] = shard
        self._cache.move_to_end(sid)
        if len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)

    def __len__(self):
        return self.length

    def read_sample(self, idx):
        seq_pos = self._seq_pos(idx)
        sid = bisect.bisect_right(self.seq_cum, seq_pos)
        off = seq_pos - (0 if sid == 0 else self.seq_cum[sid - 1])

        if sid not in self._cache:
            self._load_shard(sid)
        buf = self._cache[sid]
        return buf['xy'][off], buf['flags'][off], int(buf['lengths'][off]), int(buf['labels'][off])

    def __getitem__(self, idx):
        xy, flags, length, label = self.read_sample(idx)
        L = min(length, 768)
        feat = torch.zeros(768, 8, dtype=torch.float32)
        if L > 0:
            coord = torch.from_numpy(xy[:L].astype(np.float32)) / 256.0
            feat[:L, 0] = coord[:, 0] / 127.0 * 2.0 - 1.0
            feat[:L, 1] = coord[:, 1] / 127.0 * 2.0 - 1.0
            if L >= 2:
                feat[1:L, 2] = feat[1:L, 0] - feat[0:L-1, 0]
                feat[1:L, 3] = feat[1:L, 1] - feat[0:L-1, 1]
            f = torch.from_numpy(flags[:L].astype(np.uint8))
            feat[:L, 4] = (f & 1).float()
            feat[:L, 5] = ((f >> 1) & 1).float()
            feat[:L, 6] = ((f >> 2) & 1).float()
            if L > 1:
                feat[:L, 7] = torch.linspace(0, 1, L)
            else:
                feat[0, 7] = 0.0

        mask = torch.zeros(768, dtype=torch.bool)
        mask[:L] = True
        return feat, mask, label


# ==================== ShardBatchSampler ====================

class ShardBatchSampler(Sampler):
    """每个 batch 来自同一个 .npz shard, 避免频繁随机解压"""

    def __init__(self, dataset, batch_size, drop_last=True, shuffle=True, seed=42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.shard_ranges = dataset.shard_ranges  # 使用数据集预计算的边界

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        shard_ids = np.arange(len(self.shard_ranges))
        if self.shuffle:
            rng.shuffle(shard_ids)
        for sid in shard_ids:
            start, end = self.shard_ranges[sid]
            indices = np.arange(start, end)
            if self.shuffle:
                rng.shuffle(indices)
            for i in range(0, len(indices), self.batch_size):
                batch = indices[i:i + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch.tolist()

    def __len__(self):
        total = 0
        for start, end in self.shard_ranges:
            n = end - start
            total += (n // self.batch_size) if self.drop_last else math.ceil(n / self.batch_size)
        return total


# ==================== Model ====================

class TrajOnlyModel(nn.Module):
    """纯轨迹分类模型: TrajectoryEncoder + MLP Classifier"""

    def __init__(self, num_classes=7356, d_model=256, nhead=8, num_layers=4,
                 fusion_dim=512, dropout=0.2):
        super().__init__()
        self.encoder = TrajectoryEncoder(
            input_dim=8, d_model=d_model, nhead=nhead,
            num_layers=num_layers, max_len=768, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_classes),
        )

    def forward(self, seq, mask):
        feat = self.encoder(seq, mask)
        return self.classifier(feat)


# ==================== Training ====================

def _epoch_num(path):
    m = re.search(r'traj_epoch(\d+)\.pth', os.path.basename(path))
    return int(m.group(1)) if m else -1


def main():
    atexit.register(_save_interrupt)
    signal.signal(signal.SIGINT, _on_interrupt)
    signal.signal(signal.SIGTERM, _on_interrupt)
    global _interrupt_ctx, _interrupted, _normal_exit

    parser = argparse.ArgumentParser(description='Trajectory-Only Training')
    parser.add_argument('--seq_dir', default='olhwdb_seq_768')
    parser.add_argument('--img_dir', default='olhwdb_processed')
    parser.add_argument('--model_dir', type=str, default='model_data_traj_only')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--eval_batch', type=int, default=256)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max_cache', type=int, default=4)
    parser.add_argument('--eval_every', type=int, default=2)
    parser.add_argument('--warmup_epochs', type=int, default=3)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--seq_d_model', type=int, default=256)
    parser.add_argument('--seq_nhead', type=int, default=8)
    parser.add_argument('--seq_layers', type=int, default=4)
    parser.add_argument('--fusion_dim', type=int, default=512)
    parser.add_argument('--extra_seq_positions', type=str, default='3347663',
                        help='seq 中多余样本位置')
    parser.add_argument('--max_steps_per_epoch', type=int, default=0)
    parser.add_argument('--early_stop_patience', type=int, default=0)
    parser.add_argument('--no_resume', action='store_true')
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--resume_weights_only', action='store_true',
                        help='只加载模型权重, 不加载 optimizer/scheduler')
    parser.add_argument('--comment', type=str, default='traj_only')
    args = parser.parse_args()
    args.warmup_epochs = min(args.warmup_epochs, max(0, args.epochs - 1))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[Device] {device}, AMP: {'BF16' if amp_dtype == torch.bfloat16 else 'FP16'}")
    if device.type == 'cuda':
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    # 标签表
    label_map_path = os.path.join(args.seq_dir, 'label_map.json')
    if not os.path.exists(label_map_path):
        label_map_path = os.path.join(args.img_dir, 'label_map.json')
    with open(label_map_path, 'r', encoding='utf-8') as f:
        label_map = json.load(f)
    num_classes = len(label_map['id_to_char'])
    print(f"[Data] {num_classes} classes")

    # 数据集
    extra_train = [int(x) for x in args.extra_seq_positions.split(',') if x.strip()] if args.extra_seq_positions else None
    train_set = TrajOnlyDataset(args.seq_dir, label_map_path, 'train',
                                 max_cache=args.max_cache,
                                 extra_seq_positions=extra_train)
    test_set  = TrajOnlyDataset(args.seq_dir, label_map_path, 'test',
                                 max_cache=args.max_cache)
    print(f"[Data] Train: {len(train_set):,}, Test: {len(test_set):,}")

    ctx = 'spawn' if sys.platform == 'win32' and args.workers > 0 else None
    train_sampler = ShardBatchSampler(train_set, batch_size=args.batch,
                                       drop_last=True, shuffle=True, seed=42)
    train_loader = DataLoader(train_set, batch_sampler=train_sampler,
                               num_workers=args.workers, pin_memory=True,
                               prefetch_factor=(2 if args.workers > 0 else None),
                               multiprocessing_context=ctx,
                               persistent_workers=(args.workers > 0))
    test_loader = DataLoader(test_set, batch_size=args.eval_batch, shuffle=False,
                              num_workers=args.workers, pin_memory=True,
                              multiprocessing_context=ctx)

    # 模型
    model = TrajOnlyModel(
        num_classes=num_classes, d_model=args.seq_d_model,
        nhead=args.seq_nhead, num_layers=args.seq_layers,
        fusion_dim=args.fusion_dim, dropout=args.dropout,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"[Model] TrajOnly (d={args.seq_d_model} L={args.seq_layers}) {params:,} params")

    # Optimizer & Scheduler
    def build_param_groups(model, weight_decay=0.05):
        decay, no_decay = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if (param.ndim == 1 or name.endswith(".bias")
                or "pos_embed" in name
                or "norm" in name.lower() or "ln" in name.lower()):
                no_decay.append(param)
            else:
                decay.append(param)
        groups = []
        if decay: groups.append({"params": decay, "weight_decay": weight_decay})
        if no_decay: groups.append({"params": no_decay, "weight_decay": 0.0})
        return groups

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(build_param_groups(model, weight_decay=0.05),
                                   lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0,
        total_iters=args.warmup_epochs) if args.warmup_epochs > 0 else None
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs - args.warmup_epochs)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[s for s in [warmup, cosine] if s is not None],
        milestones=[args.warmup_epochs]) if warmup else cosine

    # 日志
    os.makedirs(args.model_dir, exist_ok=True)
    run_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    tag = f"traj_only_d{args.seq_d_model}_L{args.seq_layers}_b{args.batch}"
    if args.comment: tag += f"_{args.comment}"
    log_root = os.path.join('logs', f"{tag}_{run_time}")
    os.makedirs(log_root, exist_ok=True)
    writer = SummaryWriter(log_dir=log_root)
    csv_path = os.path.join(log_root, 'metrics.csv')
    csv_f = open(csv_path, 'w', newline='')
    csv_w = csv.writer(csv_f)
    csv_w.writerow(['epoch', 'loss', 'top1', 'top5', 'lr', 'time_s'])
    print(f"[Log] {log_root}")

    # Resume (优先 interrupt > last > best > epoch*)
    start_epoch, best_acc, resume_batch, no_improve = 0, 0.0, 0, 0
    resume_path = args.resume if args.resume else ''
    if not resume_path and not args.no_resume:
        for name in ['traj_interrupt.pth', 'traj_last.pth', 'traj_best.pth']:
            p = os.path.join(args.model_dir, name)
            if os.path.exists(p):
                resume_path = p; print(f"[Resume] Found {name}"); break
        if not resume_path:
            ckpts = glob(os.path.join(args.model_dir, 'traj_epoch*.pth'))
            if ckpts: resume_path = max(ckpts, key=_epoch_num)

    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        if args.resume_weights_only:
            best_acc = ckpt.get('best_acc', 0.0)
            start_epoch = 0; resume_batch = 0
            print(f"[Resume] Weights-only from {resume_path}, best_acc={best_acc:.2f}%")
        else:
            start_epoch = ckpt.get('epoch', 0)
            best_acc = ckpt.get('best_acc', 0.0)
            resume_batch = ckpt.get('batch', 0)
            no_improve = ckpt.get('no_improve', 0)  # 恢复 early stop 计数
            try: optimizer.load_state_dict(ckpt['optimizer'])
            except: pass
            try: scheduler.load_state_dict(ckpt['scheduler'])
            except: pass
            if resume_batch > 0:
                train_sampler.epoch = ckpt.get('sampler_epoch', start_epoch)
                print(f"[Resume] epoch={start_epoch}, batch={resume_batch}, best_acc={best_acc:.2f}% no_improve={no_improve}")
            else:
                train_sampler.epoch = start_epoch
                print(f"[Resume] epoch={start_epoch}, best_acc={best_acc:.2f}%")

    # ==================== Training Loop ====================

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss, batches = 0.0, 0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"E{epoch+1:2d}/{args.epochs}", ncols=100)
        for i, (feat, mask, y) in enumerate(pbar):
            # Step 级续训: 跳过已跑 batch
            if resume_batch > 0 and i < resume_batch:
                if i == resume_batch - 1:
                    print(f"\n[Resume] Skipped {resume_batch} batches, continuing from batch {resume_batch}")
                continue
            feat = feat.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', dtype=amp_dtype):
                out = model(feat, mask)
                loss = criterion(out, y)

            if not torch.isfinite(loss):
                continue

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=False)
            optimizer.step()

            total_loss += loss.item()
            batches += 1
            pbar.set_postfix(loss=f"{loss.item():.3f}")
            if batches % 20 == 0:
                writer.add_scalar('Step/loss', loss.item(), epoch * len(train_loader) + batches)

            _interrupt_ctx = {
                'epoch': epoch, 'batch': i + 1, 'sampler_epoch': train_sampler.epoch - 1,
                'model': model, 'optimizer': optimizer,
                'scheduler': scheduler, 'best_acc': best_acc, 'no_improve': no_improve,
                'num_classes': num_classes, 'label_map': label_map,
                'model_dir': args.model_dir,
            }
            if _interrupted:
                _save_interrupt()
                sys.exit(0)

            if args.max_steps_per_epoch > 0 and batches >= args.max_steps_per_epoch:
                break

        resume_batch = 0  # 跳过仅作用于第一个 epoch
        scheduler.step()
        train_time = time.time() - t0

        do_eval = ((epoch + 1) % args.eval_every == 0) or (epoch + 1 == args.epochs)
        top1, top5 = 0.0, 0.0
        if do_eval:
            print(f"[Eval] Running test set ({len(test_set):,} samples)...")
            model.eval()
            c1, c5, total = 0.0, 0.0, 0
            with torch.no_grad():
                for feat, mask, y in tqdm(test_loader, desc="Eval", ncols=100):
                    feat = feat.to(device, non_blocking=True)
                    mask = mask.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    with torch.amp.autocast('cuda', dtype=amp_dtype):
                        out = model(feat, mask)
                    a1, a5 = accuracy_count(out, y, topk=(1, 5))
                    c1 += a1; c5 += a5; total += y.size(0)
            top1 = 100.0 * c1 / total
            top5 = 100.0 * c5 / total
            model.train()

        avg_loss = total_loss / max(batches, 1)

        if is_best := (do_eval and top1 > best_acc):
            best_acc = top1; no_improve = 0
        elif do_eval:
            no_improve += 1

        writer.add_scalar('Epoch/loss', avg_loss, epoch + 1)
        writer.add_scalar('Epoch/lr', optimizer.param_groups[0]['lr'], epoch + 1)
        if do_eval:
            writer.add_scalar('Epoch/top1', top1, epoch + 1)
            writer.add_scalar('Epoch/top5', top5, epoch + 1)

        csv_w.writerow([epoch + 1, avg_loss,
                        f'{top1:.2f}' if do_eval else '',
                        f'{top5:.2f}' if do_eval else '',
                        optimizer.param_groups[0]['lr'], train_time])
        csv_f.flush()

        print(f"Epoch {epoch+1:3d}: loss={avg_loss:.4f}  top1={top1:.2f}%  top5={top5:.2f}%  "
              f"lr={optimizer.param_groups[0]['lr']:.6f}  time={train_time:.0f}s"
              f"{' *BEST*' if is_best else ''}{' (eval)' if do_eval else ''}")

        ckpt = {
            'epoch': epoch + 1, 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'best_acc': best_acc, 'no_improve': no_improve,
            'num_classes': num_classes, 'label_map': label_map,
            'model_type': 'traj_only',
            'args': vars(args),
        }
        torch.save(ckpt, os.path.join(args.model_dir, 'traj_last.pth'))
        int_path = os.path.join(args.model_dir, 'traj_interrupt.pth')
        if os.path.exists(int_path):
            os.remove(int_path)
        if is_best:
            torch.save(ckpt, os.path.join(args.model_dir, 'traj_best.pth'))
            print(f"  Saved best: {best_acc:.2f}%")
        if (epoch + 1) % 10 == 0:
            torch.save(ckpt, os.path.join(args.model_dir, f'traj_epoch{epoch+1}.pth'))

        should_stop = (args.early_stop_patience > 0 and no_improve >= args.early_stop_patience)
        if should_stop:
            print(f"[EarlyStop] No improvement for {no_improve} evals. Stop.")
            break

    _normal_exit = True
    # 正常结束清理 interrupt
    int_path = os.path.join(args.model_dir, 'traj_interrupt.pth')
    if os.path.exists(int_path):
        os.remove(int_path)
    print(f"\nFinished. Best Top-1: {best_acc:.2f}%")
    print(f"Model: {args.model_dir}/traj_best.pth")
    writer.close()
    csv_f.close()


if __name__ == '__main__':
    main()
