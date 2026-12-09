"""
StrokeFormer 消融实验: 评估各模态/特征的贡献
使用预提取 Swin 特征 + 轨迹数据, 快速评估
"""

import torch
import torch.nn as nn
import numpy as np
import os, json, sys, bisect
from collections import OrderedDict
from tqdm import tqdm

from train_strokeformer import (
    StrokeFormer, StrokeFormerFeatDataset, TrajectoryEncoder,
    build_param_groups, accuracy_count
)


class FeatInferenceModel(nn.Module):
    """推理包装器: 跳过 Swin forward, 直接用预提取的 img_feat + seq → fusion

    等价于 StrokeFormer.forward() 但 img_feat 已经是 768d 向量,
    不经过 img_encoder。
    """
    def __init__(self, full_model):
        super().__init__()
        self.seq_encoder = full_model.seq_encoder
        self.fusion = full_model.fusion

    def forward(self, img_feat, seq, mask):
        seq_feat = self.seq_encoder(seq, mask)
        combined = torch.cat([img_feat, seq_feat], dim=1)
        return self.fusion(combined)


def evaluate(model, dataset, device, modify_img=None, modify_seq=None,
             batch_size=256, max_samples=0, desc="Eval"):
    """评估模型, 可选修改 img_feat 或 seq 输入用于消融

    modify_img(img_feat) -> img_feat   # None=不改, zero=全零
    modify_seq(seq, mask) -> (seq, mask)  # 修改轨迹特征
    """
    model.eval()
    c1, c5, total = 0.0, 0.0, 0
    n = min(len(dataset), max_samples) if max_samples > 0 else len(dataset)

    # 用 shuffle=False 的 DataLoader
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=True)

    with torch.no_grad():
        pbar = tqdm(loader, desc=desc, ncols=100)
        for img_feat, seq, mask, y in pbar:
            if total >= n:
                break

            # 修改图像特征
            if modify_img is not None:
                img_feat = modify_img(img_feat)

            # 修改轨迹特征
            if modify_seq is not None:
                seq, mask = modify_seq(seq, mask)

            img_feat = img_feat.to(device, non_blocking=True)
            seq = seq.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model(img_feat, seq, mask)

            a1, a5 = accuracy_count(out, y, topk=(1, 5))
            c1 += a1
            c5 += a5
            total += y.size(0)

            if max_samples > 0 and total >= n:
                break

    top1 = 100.0 * c1 / total if total > 0 else 0
    top5 = 100.0 * c5 / total if total > 0 else 0
    return top1, top5, total


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[Device] {device}")

    # 构建完整模型, 提取 seq_encoder + fusion 用于快速消融
    print("[Init] Building StrokeFormer...")
    full_model = StrokeFormer(
        num_classes=7356, img_backbone='swin',
        seq_d_model=256, seq_nhead=8, seq_layers=4, fusion_dim=512,
        drop_path=0.0, dropout=0.2,
    ).to(device)

    ckpt_path = 'model_data/strokeformer_final.pth'
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    full_model.load_state_dict(ckpt['model'], strict=True)
    full_model.eval()

    # 用特征推理包装器 (跳过 Swin, 直接用预提取特征)
    model = FeatInferenceModel(full_model).to(device)
    model.eval()
    del full_model  # 释放 Swin 显存
    print(f"[Init] Loaded {ckpt_path}, using FeatInference wrapper")

    # 数据集 (预提取特征 + 轨迹)
    feat_dir = 'olhwdb_swin_feat'
    seq_dir = 'olhwdb_seq_768'
    test_set = StrokeFormerFeatDataset(
        feat_dir, seq_dir, 'test', augment=False, max_cache=4,
        extra_seq_positions=None)

    # 对齐检查
    print(f"[Data] Test: {len(test_set):,} samples")
    print("[Check] Verifying feat/seq alignment...")
    ok = True
    for pos in [0, len(test_set)//2, len(test_set)-1]:
        fl = test_set._get_feat_label(pos)
        sp = test_set._seq_pos(pos)
        sl = test_set._get_seq_label(sp)
        if fl != sl:
            print(f"  MISMATCH at {pos:,}: feat={fl}, seq={sl}")
            ok = False
    if ok:
        print("  Alignment OK")

    # 评估完整 test set (395k 样本, ~10min)
    max_n = 0  # 0 = 全部
    batch_sz = 512  # 不用 Swin 时 batch 可以很大

    results = {}

    # ===== 1. Baseline: 完整模型 =====
    print("\n" + "=" * 60)
    print("[1/8] Baseline (Full Model)")
    top1, top5, n = evaluate(model, test_set, device, batch_size=batch_sz,
                              max_samples=max_n, desc="Full")
    results['Full (图像 + 轨迹, 8特征)'] = (top1, top5)
    print(f"  Top-1: {top1:.2f}%  Top-5: {top5:.2f}%  ({n:,} samples)")

    # ===== 2. 图像 Only =====
    print("\n[2/8] Image Only (轨迹特征置零)")
    top1, top5, n = evaluate(
        model, test_set, device, batch_size=batch_sz, max_samples=max_n,
        modify_seq=lambda s, m: (torch.zeros_like(s), m),
        desc="ImgOnly")
    results['Image Only (轨迹=0)'] = (top1, top5)
    print(f"  Top-1: {top1:.2f}%  Top-5: {top5:.2f}%")

    # ===== 3. 轨迹 Only =====
    print("\n[3/8] Trajectory Only (图像特征置零)")
    top1, top5, n = evaluate(
        model, test_set, device, batch_size=batch_sz, max_samples=max_n,
        modify_img=lambda f: torch.zeros_like(f),
        desc="TrajOnly")
    results['Trajectory Only (图像=0)'] = (top1, top5)
    print(f"  Top-1: {top1:.2f}%  Top-5: {top5:.2f}%")

    # ===== 4. 无 dx/dy =====
    print("\n[4/8] Without dx, dy (位置变化率)")
    def no_dxdy(seq, mask):
        s = seq.clone()
        s[:, :, 2:4] = 0.0
        return s, mask
    top1, top5, n = evaluate(
        model, test_set, device, batch_size=batch_sz, max_samples=max_n,
        modify_seq=no_dxdy, desc="NoDxDy")
    results['w/o dx, dy'] = (top1, top5)
    print(f"  Top-1: {top1:.2f}%  Top-5: {top5:.2f}%  Δ={top1 - results['Full (图像 + 轨迹, 8特征)'][0]:+.2f}%")

    # ===== 5. 无笔画标志 =====
    print("\n[5/8] Without Stroke Flags (pen_down, stroke_start, stroke_end)")
    def no_flags(seq, mask):
        s = seq.clone()
        s[:, :, 4:7] = 0.0
        return s, mask
    top1, top5, n = evaluate(
        model, test_set, device, batch_size=batch_sz, max_samples=max_n,
        modify_seq=no_flags, desc="NoFlags")
    results['w/o stroke flags'] = (top1, top5)
    print(f"  Top-1: {top1:.2f}%  Top-5: {top5:.2f}%  Δ={top1 - results['Full (图像 + 轨迹, 8特征)'][0]:+.2f}%")

    # ===== 6. 无 progress =====
    print("\n[6/8] Without Progress (时序位置)")
    def no_progress(seq, mask):
        s = seq.clone()
        s[:, :, 7] = 0.0
        return s, mask
    top1, top5, n = evaluate(
        model, test_set, device, batch_size=batch_sz, max_samples=max_n,
        modify_seq=no_progress, desc="NoProgress")
    results['w/o progress'] = (top1, top5)
    print(f"  Top-1: {top1:.2f}%  Top-5: {top5:.2f}%  Δ={top1 - results['Full (图像 + 轨迹, 8特征)'][0]:+.2f}%")

    # ===== 7. 轨迹反向 =====
    print("\n[7/8] Reversed Trajectory (笔画顺序翻转)")
    def reverse_seq(seq, mask):
        B, L, D = seq.shape
        s_rev = seq.clone()
        for b in range(B):
            n = int(mask[b].sum().item())
            if n > 1:
                s_rev[b, :n, :2] = torch.flip(seq[b, :n, :2], dims=[0])
                s_rev[b, :n, 4:7] = torch.flip(seq[b, :n, 4:7], dims=[0])
                # 重算 dx/dy
                r = s_rev[b, :n]
                if n >= 2:
                    s_rev[b, 1:n, 2] = r[1:n, 0] - r[0:n-1, 0]
                    s_rev[b, 1:n, 3] = r[1:n, 1] - r[0:n-1, 1]
                s_rev[b, 0, 2:4] = 0.0
        return s_rev, mask
    top1, top5, n = evaluate(
        model, test_set, device, batch_size=batch_sz, max_samples=max_n,
        modify_seq=reverse_seq, desc="Reversed")
    results['Reversed (翻转笔画顺序)'] = (top1, top5)
    print(f"  Top-1: {top1:.2f}%  Top-5: {top5:.2f}%  Δ={top1 - results['Full (图像 + 轨迹, 8特征)'][0]:+.2f}%")

    # ===== 8. 打乱笔画顺序 =====
    print("\n[8/8] Shuffled Strokes (随机打乱笔画顺序)")
    def shuffle_strokes(seq, mask):
        B, L, D = seq.shape
        s_out = seq.clone()
        rng = np.random.default_rng(42)
        for b in range(B):
            n = int(mask[b].sum().item())
            if n <= 1:
                continue
            s = s_out[b]
            stroke_starts = [0]
            for i in range(1, n):
                if s[i, 5].item() > 0.5:
                    stroke_starts.append(i)
            strokes = []
            for si in range(len(stroke_starts)):
                start = stroke_starts[si]
                end = stroke_starts[si+1] if si+1 < len(stroke_starts) else n
                if end > start:
                    strokes.append((start, end))
            if len(strokes) <= 1:
                continue
            order = list(range(len(strokes)))
            rng.shuffle(order)
            new_seq = torch.zeros_like(s[:n])
            pos = 0
            for oi in order:
                st, ed = strokes[oi]
                length = ed - st
                new_seq[pos:pos+length, :2] = s[st:ed, :2]
                new_seq[pos:pos+length, 4:7] = s[st:ed, 4:7]
                if pos > 0:
                    new_seq[pos, 5] = 1.0
                pos += length
            for i in range(1, n):
                new_seq[i, 2] = new_seq[i, 0] - new_seq[i-1, 0]
                new_seq[i, 3] = new_seq[i, 1] - new_seq[i-1, 1]
            new_seq[:n, 7] = torch.linspace(0, 1, n)
            s_out[b, :n] = new_seq
        return s_out, mask

    top1, top5, n = evaluate(
        model, test_set, device, batch_size=batch_sz, max_samples=max_n,
        modify_seq=shuffle_strokes, desc="Shuffled")
    results['Shuffled Strokes (打乱笔画)'] = (top1, top5)
    print(f"  Top-1: {top1:.2f}%  Top-5: {top5:.2f}%  Δ={top1 - results['Full (图像 + 轨迹, 8特征)'][0]:+.2f}%")

    # ===== 汇总报告 =====
    print("\n" + "=" * 70)
    print("消融实验报告")
    print("=" * 70)
    print(f"{'实验':<35s} {'Top-1':>8s} {'Top-5':>8s} {'Δ Top-1':>10s}")
    print("-" * 70)

    baseline_top1 = results['Full (图像 + 轨迹, 8特征)'][0]

    for name, (t1, t5) in results.items():
        delta = t1 - baseline_top1
        delta_str = f"{delta:+.2f}%" if name != 'Full (图像 + 轨迹, 8特征)' else "  baseline"
        print(f"{name:<35s} {t1:7.2f}% {t5:7.2f}% {delta_str:>10s}")

    print("=" * 70)

    # 保存 JSON
    report = {
        'model': 'StrokeFormer (Swin + Traj Encoder + Fusion)',
        'baseline_top1': baseline_top1,
        'test_samples': n,
        'results': {k: {'top1': round(v[0], 2), 'top5': round(v[1], 2)} for k, v in results.items()},
    }
    with open('ablation_results.json', 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport saved to ablation_results.json")


if __name__ == '__main__':
    main()
