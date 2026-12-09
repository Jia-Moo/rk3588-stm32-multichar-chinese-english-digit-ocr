"""
CASIA 汉字识别 ResNet18 训练脚本 (7356 类)
ShardBatchSampler + mmap uint8 + AMP + speed profiling + TensorBoard
"""

import math
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.tensorboard import SummaryWriter
import torchvision.models as models
import torchvision.transforms as T
import numpy as np
import os, sys, json, argparse, time, re, bisect, csv
from glob import glob
from collections import OrderedDict
from datetime import datetime
from tqdm import tqdm


class CASIADataset(Dataset):
    """CASIA — mmap uint8 缓存 + 二分索引 + LRU"""

    def __init__(self, data_dir, split='train', augment=False, max_cache=1):
        self.data_dir = data_dir
        self.split = split
        with open(os.path.join(data_dir, split, 'shards.json'), 'r') as f:
            meta = json.load(f)
        self._total = meta['total']
        self.shards = meta['shards']

        self.cum_sizes = []
        acc = 0
        for s in self.shards:
            acc += s['size']
            self.cum_sizes.append(acc)

        self.aug = T.Compose([
            T.RandomAffine(degrees=3, translate=(0.03, 0.03), scale=(0.95, 1.05),
                           interpolation=T.InterpolationMode.BILINEAR, fill=0),
        ]) if augment else None

        self._cache = OrderedDict()
        self.max_cache = max_cache

    def _resolve_path(self, path):
        if os.path.isabs(path): return path
        p1 = os.path.join(self.data_dir, self.split, path)
        if os.path.exists(p1): return p1
        p2 = os.path.join(self.data_dir, path)
        if os.path.exists(p2): return p2
        return path

    def _load(self, sid):
        if sid in self._cache:
            self._cache.move_to_end(sid)
            return
        ip = self._resolve_path(self.shards[sid]['path'])
        img = np.load(ip, mmap_mode='r')
        lbl = np.load(ip.replace('_img.npy', '_lbl.npy'), mmap_mode='r')
        self._cache[sid] = (img, lbl)
        self._cache.move_to_end(sid)
        if len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)

    def __len__(self): return self._total

    def __getitem__(self, idx):
        sid = bisect.bisect_right(self.cum_sizes, idx)
        off = idx - (0 if sid == 0 else self.cum_sizes[sid - 1])
        if sid not in self._cache:
            self._load(sid)
        img_buf, lbl_buf = self._cache[sid]
        t = torch.from_numpy(img_buf[off].astype(np.float32)).unsqueeze(0).mul_(1.0 / 255.0)
        if self.aug is not None:
            t = self.aug(t)
        return t, int(lbl_buf[off])


class ShardBatchSampler(Sampler):
    """每个 batch 来自同一个 shard, 避免 mmap 文件频繁随机切换"""

    def __init__(self, dataset, batch_size, drop_last=True, shuffle=True, seed=42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.shard_ranges = []
        start = 0
        for s in dataset.shards:
            end = start + s['size']
            self.shard_ranges.append((start, end))
            start = end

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


def build_model(num_classes, fast=True):
    """ResNet18 — fast: stride=2 (64×64), precise: stride=1 (128×128)"""
    model = models.resnet18(weights=None)
    stride = 2 if fast else 1
    model.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=stride, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def accuracy_count(output, target, topk=(1, 5)):
    with torch.no_grad():
        maxk = max(topk)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        return [correct[:k].reshape(-1).float().sum().item() for k in topk]


def _epoch_num(path):
    m = re.search(r'hanzi_epoch(\d+)\.pth', os.path.basename(path))
    return int(m.group(1)) if m else -1


def main():
    parser = argparse.ArgumentParser(description='CASIA ResNet18 Training')
    parser.add_argument('--data_dir', default='casia_processed')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.02)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max_cache', type=int, default=1)
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--no_resume', action='store_true')
    parser.add_argument('--aug', action='store_true', help='CPU 数据增强 (默认关闭)')
    parser.add_argument('--eval_every', type=int, default=2, help='每 N 个 epoch 评估一次')
    parser.add_argument('--precise', action='store_true', help='stride=1 高精度模型 (默认 stride=2 快速版)')
    parser.add_argument('--no_amp', action='store_true', help='禁用 AMP')
    parser.add_argument('--log_dir', default='logs', help='TensorBoard 和 CSV 日志目录')
    parser.add_argument('--comment', default='', help='experiment 备注, 加到日志名')
    parser.add_argument('--finetune_from', type=str, default='', help='仅加载模型权重, 重新初始化 optimizer/scheduler (微调)')
    parser.add_argument('--model_dir', type=str, default='', help='模型保存目录 (默认 model_data)')
    args = parser.parse_args()

    # 日志初始化
    run_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    tag = f"casia_{'precise' if args.precise else 'fast'}_b{args.batch}"
    if args.comment: tag += f"_{args.comment}"
    log_root = os.path.join(args.log_dir, f"{tag}_{run_time}")
    os.makedirs(log_root, exist_ok=True)

    writer = SummaryWriter(log_dir=log_root)
    csv_path = os.path.join(log_root, 'metrics.csv')
    csv_file = open(csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['epoch', 'loss', 'top1', 'top5', 'lr', 'train_time_s',
                         'data_ms', 'gpu_ms', 'imgs_s'])
    csv_file.flush()

    print(f"[Log] {log_root}")
    print(f"[Log] TensorBoard: tensorboard --logdir {log_root}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Device] {device}")
    if device.type == 'cuda':
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
        print(f"[GPU] Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    with open(os.path.join(args.data_dir, 'label_map.json'), 'r', encoding='utf-8') as f:
        label_map = json.load(f)
    num_classes = len(label_map['id_to_char'])
    print(f"[Data] {num_classes} classes")

    train_set = CASIADataset(args.data_dir, 'train', augment=args.aug, max_cache=args.max_cache)
    test_set  = CASIADataset(args.data_dir, 'test',  augment=False, max_cache=args.max_cache)
    print(f"[Data] Train: {len(train_set):,}, Test: {len(test_set):,}")
    print(f"[Aug]   {'ON' if args.aug else 'OFF'}")

    ctx = 'spawn' if sys.platform == 'win32' and args.workers > 0 else None
    train_sampler = ShardBatchSampler(train_set, batch_size=args.batch,
                                      drop_last=True, shuffle=True, seed=42)
    train_loader = DataLoader(train_set, batch_sampler=train_sampler,
                              num_workers=args.workers,
                              pin_memory=(device.type == 'cuda'),
                              prefetch_factor=(2 if args.workers > 0 else None),
                              multiprocessing_context=ctx,
                              persistent_workers=(args.workers > 0))
    test_loader = DataLoader(test_set, batch_size=args.batch, shuffle=False,
                             num_workers=args.workers,
                             pin_memory=(device.type == 'cuda'),
                             multiprocessing_context=ctx)

    fast = not args.precise
    model = build_model(num_classes, fast=fast).to(device)
    print(f"[Model] ResNet18 (conv1 stride={'2' if fast else '1'}, no maxpool)"
          f"  {sum(p.numel() for p in model.parameters()):,} params")

    scaler = torch.amp.GradScaler('cuda') if (device.type == 'cuda' and not args.no_amp) else None
    print(f"[AMP] Mixed precision: {scaler is not None}")

    # TensorBoard hyperparams
    writer.add_text('hparams', json.dumps({
        'batch': args.batch, 'epochs': args.epochs, 'lr': args.lr,
        'workers': args.workers, 'precise': args.precise, 'amp': scaler is not None,
        'model': f"ResNet18 conv1 stride={'1' if args.precise else '2'}, no maxpool",
        'params': sum(p.numel() for p in model.parameters()),
        'classes': num_classes,
    }, indent=2))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    model_dir = args.model_dir if args.model_dir else os.path.join(os.path.dirname(__file__), 'model_data')
    os.makedirs(model_dir, exist_ok=True)

    start_epoch, best_acc = 0, 0.0

    # --finetune_from: 只加载模型权重, 重新 optimizer/scheduler
    if args.finetune_from:
        if not os.path.exists(args.finetune_from):
            print(f"[Error] finetune_from not found: {args.finetune_from}")
            sys.exit(1)
        ckpt = torch.load(args.finetune_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        best_acc = ckpt.get('best_acc', 0.0)
        print(f"[Finetune] Model only: {args.finetune_from}  best_acc={best_acc:.2f}%")
    else:
        # 普通 resume
        resume_path = args.resume if args.resume else ''
        if not resume_path and not args.no_resume:
            last = os.path.join(model_dir, 'hanzi_last.pth')
            if os.path.exists(last):
                resume_path = last
            else:
                ckpts = glob(os.path.join(model_dir, 'hanzi_epoch*.pth'))
                if ckpts: resume_path = max(ckpts, key=_epoch_num)
                elif os.path.exists(os.path.join(model_dir, 'hanzi_resnet18.pth')):
                    resume_path = os.path.join(model_dir, 'hanzi_resnet18.pth')

        if resume_path and os.path.exists(resume_path):
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model'])
            start_epoch = ckpt.get('epoch', 0)
            best_acc = ckpt.get('best_acc', 0.0)
            if 'optimizer' in ckpt: optimizer.load_state_dict(ckpt['optimizer'])
            if 'scheduler' in ckpt: scheduler.load_state_dict(ckpt['scheduler'])
            if scaler is not None and ckpt.get('scaler') is not None:
                scaler.load_state_dict(ckpt['scaler'])
            print(f"[Resume] epoch={start_epoch}, best_acc={best_acc:.2f}%")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss, batches = 0.0, 0
        data_time_ms, gpu_time_ms = 0.0, 0.0
        epoch_t0 = time.time()
        t_gpu_end = time.time()

        pbar = tqdm(train_loader, desc=f"E{epoch+1:2d}/{args.epochs}", ncols=80)
        for x, y in pbar:
            # data_time = 从上一轮 GPU 结束到本轮数据就绪的等待时间
            t_data_ready = time.time()
            data_time_ms += (t_data_ready - t_gpu_end) * 1000.0

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    out = model(x); loss = criterion(out, y)
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            else:
                out = model(x); loss = criterion(out, y)
                loss.backward(); optimizer.step()
            total_loss += loss.item(); batches += 1
            pbar.set_postfix(loss=f"{loss.item():.3f}")

            t_gpu_end = time.time()
            gpu_time_ms += (t_gpu_end - t_data_ready) * 1000.0

            if batches % 20 == 0:
                avg_data = data_time_ms / batches
                avg_gpu  = gpu_time_ms / batches
                imgs_s   = batches * args.batch / (time.time() - epoch_t0)
                print(f"[Speed] data={avg_data:.0f}ms  gpu={avg_gpu:.0f}ms  "
                      f"batch={batches}  imgs/s={imgs_s:.0f}")
                # TensorBoard per-step
                gstep = epoch * len(train_loader) + batches
                writer.add_scalar('Step/loss', loss.item(), gstep)
                writer.add_scalar('Step/imgs_s', imgs_s, gstep)

        scheduler.step()
        train_time = time.time() - epoch_t0

        do_eval = ((epoch + 1) % args.eval_every == 0) or (epoch + 1 == args.epochs)
        top1, top5 = 0.0, 0.0

        if do_eval:
            print(f"[Eval] Running full test set ({len(test_set):,} images)...")
            model.eval()
            top1_correct, top5_correct, test_total = 0.0, 0.0, 0
            with torch.no_grad():
                for x, y in tqdm(test_loader, desc="Eval", ncols=80):
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    c1, c5 = accuracy_count(model(x), y, topk=(1, 5))
                    top1_correct += c1; top5_correct += c5; test_total += y.size(0)
            top1 = 100.0 * top1_correct / test_total
            top5 = 100.0 * top5_correct / test_total
            model.train()

        is_best = top1 > best_acc

        avg_loss = total_loss / max(batches, 1)
        avg_data = data_time_ms / max(batches, 1)
        avg_gpu  = gpu_time_ms / max(batches, 1)
        imgs_s   = batches * args.batch / train_time if train_time > 0 else 0

        # TensorBoard epoch summary
        writer.add_scalar('Epoch/loss', avg_loss, epoch + 1)
        writer.add_scalar('Epoch/data_ms', avg_data, epoch + 1)
        writer.add_scalar('Epoch/gpu_ms', avg_gpu, epoch + 1)
        writer.add_scalar('Epoch/imgs_s', imgs_s, epoch + 1)
        writer.add_scalar('Epoch/lr', scheduler.get_last_lr()[0], epoch + 1)
        if do_eval:
            writer.add_scalar('Epoch/top1', top1, epoch + 1)
            writer.add_scalar('Epoch/top5', top5, epoch + 1)

        # CSV
        csv_writer.writerow([epoch + 1, avg_loss, top1, top5,
                             scheduler.get_last_lr()[0], train_time, avg_data, avg_gpu, imgs_s])
        csv_file.flush()

        print(f"Epoch {epoch+1:3d}: loss={avg_loss:.4f}  "
              f"top1={top1:.2f}%  top5={top5:.2f}%  "
              f"lr={scheduler.get_last_lr()[0]:.6f}  time={train_time:.0f}s"
              f"  data={avg_data:.0f}ms  gpu={avg_gpu:.0f}ms"
              f"{' *BEST*' if is_best else ''}{' (eval)' if do_eval else ''}")

        ckpt = {
            'epoch': epoch + 1, 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict() if scaler is not None else None,
            'best_acc': best_acc, 'num_classes': num_classes, 'label_map': label_map,
        }

        if is_best:
            best_acc = top1
            ckpt['best_acc'] = best_acc
            torch.save(ckpt, os.path.join(model_dir, 'hanzi_resnet18.pth'))
            print(f"  Saved best: {best_acc:.2f}%")

        torch.save(ckpt, os.path.join(model_dir, 'hanzi_last.pth'))
        if (epoch + 1) % 10 == 0:
            torch.save(ckpt, os.path.join(model_dir, f'hanzi_epoch{epoch+1}.pth'))

    print(f"\nFinished. Best Top-1: {best_acc:.2f}%")
    print(f"Model: {model_dir}/hanzi_resnet18.pth")
    print(f"Logs: {log_root}")
    print(f"TensorBoard: tensorboard --logdir {log_root}")
    writer.close()
    csv_file.close()


if __name__ == '__main__':
    main()
