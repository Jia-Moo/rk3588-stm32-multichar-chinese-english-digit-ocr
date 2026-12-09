"""
CASIA 汉字识别 Swin-Tiny 训练脚本 (7356 类)
Swin Transformer + BF16/AMP + Label Smoothing + NaN Guard
"""

import math, torch, torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os, sys, json, argparse, time, re, csv
from glob import glob
from datetime import datetime
from tqdm import tqdm

from train_casia import CASIADataset, ShardBatchSampler, accuracy_count


def build_swin(num_classes, image_size=128, patch_size=4, window_size=8,
               embed_dim=96, depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24),
               drop_path=0.1):
    """Swin-Tiny: patch=4, 32x32 tokens, 窗口注意力"""
    from torchvision.models.swin_transformer import SwinTransformer
    model = SwinTransformer(
        patch_size=[patch_size, patch_size],
        window_size=[window_size, window_size],
        embed_dim=embed_dim,
        depths=depths,
        num_heads=num_heads,
        stochastic_depth_prob=drop_path,
        num_classes=num_classes,
    )
    old = model.features[0][0]
    model.features[0][0] = nn.Conv2d(1, old.out_channels,
        kernel_size=old.kernel_size, stride=old.stride, padding=old.padding)
    return model


def build_param_groups(model, weight_decay=0.05):
    """排除 LN/bias/pos_embed/class_token 的 weight decay"""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad: continue
        if (param.ndim == 1 or name.endswith(".bias")
            or "pos_embed" in name or "class_token" in name
            or "ln" in name.lower() or "norm" in name.lower()):
            no_decay.append(param)
        else:
            decay.append(param)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def _epoch_num(path):
    m = re.search(r'hanzi_swin_epoch(\d+)\.pth', os.path.basename(path))
    return int(m.group(1)) if m else -1


def main():
    parser = argparse.ArgumentParser(description='CASIA Swin Training')
    parser.add_argument('--data_dir', default='olhwdb_processed')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--eval_batch', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max_cache', type=int, default=1)
    parser.add_argument('--eval_every', type=int, default=2)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--warmup_steps', type=int, default=0, help='按 step warmup (覆盖 warmup_epochs)')
    parser.add_argument('--no_resume', action='store_true')
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--model_dir', type=str, default='')
    parser.add_argument('--comment', type=str, default='swin')
    parser.add_argument('--aug', action='store_true', help='数据增强')
    parser.add_argument('--drop_path', type=float, default=0.1)
    args = parser.parse_args()
    args.warmup_epochs = min(args.warmup_epochs, max(0, args.epochs - 1))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_bf16 = amp_dtype == torch.bfloat16
    print(f"[Device] {device}, AMP: {'BF16' if use_bf16 else 'FP16'}")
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
    test_loader = DataLoader(test_set, batch_size=args.eval_batch, shuffle=False,
                             num_workers=args.workers, pin_memory=(device.type == 'cuda'),
                             multiprocessing_context=ctx)

    model = build_swin(num_classes, drop_path=args.drop_path).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Swin-Tiny (128x128, p=4, w=8), {params:,} params")

    scaler = torch.amp.GradScaler('cuda') if (not use_bf16) else None
    print(f"[AMP] GradScaler: {scaler is not None}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        build_param_groups(model, weight_decay=0.05),
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0,
        total_iters=args.warmup_epochs) if args.warmup_epochs > 0 else None
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs - args.warmup_epochs)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[args.warmup_epochs]
    ) if warmup else cosine

    model_dir = args.model_dir if args.model_dir else os.path.join(os.path.dirname(__file__), 'model_data_swin')
    os.makedirs(model_dir, exist_ok=True)

    run_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    tag = f"casia_swin_b{args.batch}"
    if args.comment: tag += f"_{args.comment}"
    log_root = os.path.join('logs', f"{tag}_{run_time}")
    os.makedirs(log_root, exist_ok=True)
    writer = SummaryWriter(log_dir=log_root)
    csv_path = os.path.join(log_root, 'metrics.csv')
    csv_f = open(csv_path, 'w', newline='')
    csv_w = csv.writer(csv_f)
    csv_w.writerow(['epoch', 'loss', 'top1', 'top5', 'lr', 'time_s', 'data_ms', 'gpu_ms', 'imgs_s'])
    print(f"[Log] {log_root}")

    start_epoch, best_acc = 0, 0.0
    resume_path = args.resume if args.resume else ''
    if not resume_path and not args.no_resume:
        last = os.path.join(model_dir, 'hanzi_swin_last.pth')
        if os.path.exists(last): resume_path = last
        else:
            ckpts = glob(os.path.join(model_dir, 'hanzi_swin_epoch*.pth'))
            if ckpts: resume_path = max(ckpts, key=_epoch_num)
            elif os.path.exists(os.path.join(model_dir, 'hanzi_swin.pth')):
                resume_path = os.path.join(model_dir, 'hanzi_swin.pth')

    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        start_epoch = ckpt.get('epoch', 0)
        best_acc = ckpt.get('best_acc', 0.0)
        try:
            optimizer.load_state_dict(ckpt['optimizer'])
            scheduler.load_state_dict(ckpt['scheduler'])
        except Exception as e: print(f"[Resume] Opt/Sched skip: {e}")
        if scaler is not None and ckpt.get('scaler'): scaler.load_state_dict(ckpt['scaler'])
        print(f"[Resume] epoch={start_epoch}, best_acc={best_acc:.2f}%")

    # 按 step warmup (覆盖 epoch-level warmup)
    if args.warmup_steps > 0:
        warmup_steps = args.warmup_steps
        total_steps = args.epochs * len(train_loader)
        def lr_lambda(step):
            if step < warmup_steps:
                return 0.1 + 0.9 * step / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * progress))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss, batches, skipped = 0.0, 0, 0
        data_ms, gpu_ms = 0.0, 0.0
        t0 = time.time(); t_gpu_end = t0

        pbar = tqdm(train_loader, desc=f"E{epoch+1:2d}/{args.epochs}", ncols=80)
        for x, y in pbar:
            t_data = time.time()
            data_ms += (t_data - t_gpu_end) * 1000.0
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', dtype=amp_dtype):
                out = model(x); loss = criterion(out, y)

            if not torch.isfinite(loss):
                skipped += 1
                if skipped <= 3: print(f"[Warn] NaN loss at batch {batches}, skip")
                continue

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=False)
                if not torch.isfinite(grad_norm): scaler.update(); continue
                scaler.step(optimizer); scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=False)
                if not torch.isfinite(grad_norm): optimizer.zero_grad(set_to_none=True); continue
                optimizer.step()

            total_loss += loss.item(); batches += 1
            pbar.set_postfix(loss=f"{loss.item():.3f}")
            t_gpu_end = time.time()
            gpu_ms += (t_gpu_end - t_data) * 1000.0

            # Step-level scheduler
            if args.warmup_steps > 0:
                scheduler.step()

            if batches % 20 == 0:
                avg_data = data_ms / batches; avg_gpu = gpu_ms / batches
                imgs_s = batches * args.batch / (time.time() - t0)
                print(f"[Speed] data={avg_data:.0f}ms  gpu={avg_gpu:.0f}ms  "
                      f"batch={batches}  imgs/s={imgs_s:.0f}")
                writer.add_scalar('Step/loss', loss.item(), epoch * len(train_loader) + batches)

        # Epoch-level scheduler (if not using step-level)
        if args.warmup_steps == 0:
            scheduler.step()

        if skipped > 100:
            print(f"[Error] Too many skipped batches: {skipped}. Stop.")
            break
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
                    with torch.amp.autocast('cuda', dtype=amp_dtype):
                        out = model(x)
                    a1, a5 = accuracy_count(out, y, topk=(1, 5))
                    c1 += a1; c5 += a5; total += y.size(0)
            top1 = 100.0 * c1 / total; top5 = 100.0 * c5 / total
            model.train()

        avg_loss = total_loss / max(batches, 1)
        avg_data = data_ms / max(batches, 1); avg_gpu = gpu_ms / max(batches, 1)
        imgs_s = batches * args.batch / train_time if train_time > 0 else 0

        writer.add_scalar('Epoch/loss', avg_loss, epoch + 1)
        writer.add_scalar('Epoch/lr', scheduler.get_last_lr()[0], epoch + 1)
        if do_eval: writer.add_scalar('Epoch/top1', top1, epoch + 1)

        csv_w.writerow([epoch + 1, avg_loss, f'{top1:.2f}' if do_eval else '',
                        f'{top5:.2f}' if do_eval else '',
                        scheduler.get_last_lr()[0], train_time, avg_data, avg_gpu, imgs_s])
        csv_f.flush()

        is_best = do_eval and (top1 > best_acc)
        print(f"Epoch {epoch+1:3d}: loss={avg_loss:.4f}  top1={top1:.2f}%  top5={top5:.2f}%  "
              f"lr={scheduler.get_last_lr()[0]:.6f}  time={train_time:.0f}s"
              f"{' *BEST*' if is_best else ''}{' (eval)' if do_eval else ''}")

        ckpt = {'epoch': epoch + 1, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'scaler': scaler.state_dict() if scaler is not None else None,
                'best_acc': best_acc, 'num_classes': num_classes, 'label_map': label_map,
                'model_type': 'swin'}
        if is_best:
            best_acc = top1; ckpt['best_acc'] = best_acc
            torch.save(ckpt, os.path.join(model_dir, 'hanzi_swin.pth'))
            print(f"  Saved best: {best_acc:.2f}%")
        torch.save(ckpt, os.path.join(model_dir, 'hanzi_swin_last.pth'))
        if (epoch + 1) % 10 == 0:
            torch.save(ckpt, os.path.join(model_dir, f'hanzi_swin_epoch{epoch+1}.pth'))

    print(f"\nFinished. Best Top-1: {best_acc:.2f}%")
    print(f"Model: {model_dir}/hanzi_swin.pth")
    writer.close(); csv_f.close()


if __name__ == '__main__':
    main()
