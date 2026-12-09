"""
CASIA 汉字识别 ViT 训练脚本 (7356 类)
Vision Transformer + ShardBatchSampler + AMP + TensorBoard
"""

import math, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as T
import numpy as np
from torchvision.models.vision_transformer import VisionTransformer
import os, sys, json, argparse, time, re, bisect, csv
from glob import glob
from collections import OrderedDict
from datetime import datetime
from tqdm import tqdm

# 复用现有 Dataset 和 Sampler
from train_casia import CASIADataset, ShardBatchSampler, accuracy_count


def build_vit(num_classes, image_size=128, patch_size=16,
              dim=768, depth=12, heads=12, mlp_dim=3072):
    """ViT-Base, 单通道 128x128"""
    model = VisionTransformer(
        image_size=image_size, patch_size=patch_size,
        num_layers=depth, num_heads=heads,
        hidden_dim=dim, mlp_dim=mlp_dim,
        num_classes=num_classes,
    )
    model.conv_proj = nn.Conv2d(1, dim, kernel_size=patch_size,
                                 stride=patch_size, bias=True)
    return model


def _epoch_num(path):
    m = re.search(r'hanzi_vit_epoch(\d+)\.pth', os.path.basename(path))
    return int(m.group(1)) if m else -1


def main():
    parser = argparse.ArgumentParser(description='CASIA ViT Training')
    parser.add_argument('--data_dir', default='olhwdb_processed')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max_cache', type=int, default=1)
    parser.add_argument('--eval_every', type=int, default=2)
    parser.add_argument('--no_resume', action='store_true')
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--model_dir', type=str, default='')
    parser.add_argument('--comment', type=str, default='vit')
    parser.add_argument('--aug', action='store_true', help='数据增强 (ViT推荐开启)')
    parser.add_argument('--warmup_epochs', type=int, default=5)
    args = parser.parse_args()
    args.warmup_epochs = min(args.warmup_epochs, max(0, args.epochs - 1))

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
    print(f"[Data] Train: {len(train_set):,}, Test: {len(test_set):,}  Aug: {'ON' if args.aug else 'OFF'}")

    ctx = 'spawn' if sys.platform == 'win32' and args.workers > 0 else None
    train_sampler = ShardBatchSampler(train_set, batch_size=args.batch,
                                      drop_last=True, shuffle=True, seed=42)
    train_loader = DataLoader(train_set, batch_sampler=train_sampler,
                              num_workers=args.workers, pin_memory=(device.type == 'cuda'),
                              prefetch_factor=(2 if args.workers > 0 else None),
                              multiprocessing_context=ctx, persistent_workers=(args.workers > 0))
    test_loader = DataLoader(test_set, batch_size=args.batch, shuffle=False,
                             num_workers=args.workers, pin_memory=(device.type == 'cuda'),
                             multiprocessing_context=ctx)

    model = build_vit(num_classes).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"[Model] ViT-Base (128x128, patch=16, 768d, 12L, 12H), {params:,} params")

    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    print(f"[AMP] Mixed precision: {scaler is not None}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    # Warmup + Cosine
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0,
        total_iters=args.warmup_epochs) if args.warmup_epochs > 0 else None
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup_epochs)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[args.warmup_epochs]
    ) if warmup else cosine

    model_dir = args.model_dir if args.model_dir else os.path.join(os.path.dirname(__file__), 'model_data_vit')
    os.makedirs(model_dir, exist_ok=True)

    # Logging
    run_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    tag = f"casia_vit_b{args.batch}"
    if args.comment: tag += f"_{args.comment}"
    log_root = os.path.join('logs', f"{tag}_{run_time}")
    os.makedirs(log_root, exist_ok=True)
    writer = SummaryWriter(log_dir=log_root)
    csv_path = os.path.join(log_root, 'metrics.csv')
    csv_file = open(csv_path, 'w', newline='')
    csv_w = csv.writer(csv_file)
    csv_w.writerow(['epoch', 'loss', 'top1', 'top5', 'lr', 'train_time_s', 'data_ms', 'gpu_ms', 'imgs_s'])
    print(f"[Log] {log_root}")

    # Resume
    start_epoch, best_acc = 0, 0.0
    resume_path = args.resume if args.resume else ''
    if not resume_path and not args.no_resume:
        last = os.path.join(model_dir, 'hanzi_vit_last.pth')
        if os.path.exists(last):
            resume_path = last
        else:
            ckpts = glob(os.path.join(model_dir, 'hanzi_vit_epoch*.pth'))
            if ckpts: resume_path = max(ckpts, key=_epoch_num)
            elif os.path.exists(os.path.join(model_dir, 'hanzi_vit.pth')):
                resume_path = os.path.join(model_dir, 'hanzi_vit.pth')

    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        start_epoch = ckpt.get('epoch', 0)
        best_acc = ckpt.get('best_acc', 0.0)
        if 'optimizer' in ckpt: optimizer.load_state_dict(ckpt['optimizer'])
        if 'scheduler' in ckpt:
            try:
                scheduler.load_state_dict(ckpt['scheduler'])
            except Exception as e:
                print(f"[Resume] Scheduler not loaded: {e}")
        if scaler is not None and ckpt.get('scaler') is not None:
            scaler.load_state_dict(ckpt['scaler'])
        print(f"[Resume] epoch={start_epoch}, best_acc={best_acc:.2f}%")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss, batches = 0.0, 0
        data_ms, gpu_ms = 0.0, 0.0
        t0 = time.time()
        t_gpu_end = time.time()

        pbar = tqdm(train_loader, desc=f"E{epoch+1:2d}/{args.epochs}", ncols=80)
        for x, y in pbar:
            t_data = time.time()
            data_ms += (t_data - t_gpu_end) * 1000.0
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    out = model(x); loss = criterion(out, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update()
            else:
                out = model(x); loss = criterion(out, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item(); batches += 1
            pbar.set_postfix(loss=f"{loss.item():.3f}")
            t_gpu_end = time.time()
            gpu_ms += (t_gpu_end - t_data) * 1000.0

            if batches % 20 == 0:
                avg_data = data_ms / batches
                avg_gpu  = gpu_ms / batches
                imgs_s   = batches * args.batch / (time.time() - t0)
                print(f"[Speed] data={avg_data:.0f}ms  gpu={avg_gpu:.0f}ms  "
                      f"batch={batches}  imgs/s={imgs_s:.0f}")
                writer.add_scalar('Step/loss', loss.item(), epoch * len(train_loader) + batches)
                writer.add_scalar('Step/imgs_s', imgs_s, epoch * len(train_loader) + batches)

        scheduler.step()
        train_time = time.time() - t0

        do_eval = ((epoch + 1) % args.eval_every == 0) or (epoch + 1 == args.epochs)
        top1, top5 = 0.0, 0.0
        if do_eval:
            print(f"[Eval] Running full test set ({len(test_set):,} images)...")
            model.eval()
            c1, c5, total = 0.0, 0.0, 0
            with torch.no_grad():
                for x, y in tqdm(test_loader, desc="Eval", ncols=80):
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    a1, a5 = accuracy_count(model(x), y, topk=(1, 5))
                    c1 += a1; c5 += a5; total += y.size(0)
            top1 = 100.0 * c1 / total
            top5 = 100.0 * c5 / total
            model.train()

        avg_loss = total_loss / max(batches, 1)
        avg_data = data_ms / max(batches, 1)
        avg_gpu  = gpu_ms / max(batches, 1)
        imgs_s   = batches * args.batch / train_time if train_time > 0 else 0

        writer.add_scalar('Epoch/loss', avg_loss, epoch + 1)
        writer.add_scalar('Epoch/lr', scheduler.get_last_lr()[0], epoch + 1)
        if do_eval:
            writer.add_scalar('Epoch/top1', top1, epoch + 1)
            writer.add_scalar('Epoch/top5', top5, epoch + 1)

        csv_w.writerow([epoch + 1, avg_loss,
                        f'{top1:.2f}' if do_eval else '',
                        f'{top5:.2f}' if do_eval else '',
                        scheduler.get_last_lr()[0],
                        train_time, avg_data, avg_gpu, imgs_s])
        csv_file.flush()

        is_best = do_eval and (top1 > best_acc)
        print(f"Epoch {epoch+1:3d}: loss={avg_loss:.4f}  top1={top1:.2f}%  top5={top5:.2f}%  "
              f"lr={scheduler.get_last_lr()[0]:.6f}  time={train_time:.0f}s"
              f"{' *BEST*' if is_best else ''}{' (eval)' if do_eval else ''}")

        ckpt = {
            'epoch': epoch + 1, 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict() if scaler is not None else None,
            'best_acc': best_acc, 'num_classes': num_classes, 'label_map': label_map,
            'model_type': 'vit',
        }
        if is_best:
            best_acc = top1
            ckpt['best_acc'] = best_acc
            torch.save(ckpt, os.path.join(model_dir, 'hanzi_vit.pth'))
            print(f"  Saved best: {best_acc:.2f}%")
        torch.save(ckpt, os.path.join(model_dir, 'hanzi_vit_last.pth'))
        if (epoch + 1) % 10 == 0:
            torch.save(ckpt, os.path.join(model_dir, f'hanzi_vit_epoch{epoch+1}.pth'))

    print(f"\nFinished. Best Top-1: {best_acc:.2f}%")
    print(f"Model: {model_dir}/hanzi_vit.pth")
    print(f"Logs: {log_root}")
    writer.close()
    csv_file.close()


if __name__ == '__main__':
    main()
