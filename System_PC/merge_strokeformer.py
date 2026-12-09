"""
合并 Swin 图像编码器 + Stage B seq/fusion → 单个 StrokeFormer 推理 checkpoint
输出: model_data/strokeformer_final.pth
"""

import torch
import sys, os, json

# 复用 train_strokeformer 的模型定义
from train_strokeformer import StrokeFormer, load_img_checkpoint, load_stageb_weights


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    swin_path = 'model_data_swin/hanzi_swin.pth'
    stageb_path = 'model_data_strokeformer_stageb/strokeformer.pth'
    out_path = 'model_data/strokeformer_final.pth'

    # 构建完整 StrokeFormer
    print("[Merge] Building StrokeFormer (swin + TrajEnc d=256 L=4)...")
    model = StrokeFormer(
        num_classes=7356, img_backbone='swin',
        seq_d_model=256, seq_nhead=8, seq_layers=4, fusion_dim=512,
        drop_path=0.0, dropout=0.2,
    ).to(device)

    # 载入 Swin 图像编码器权重
    print(f"[Merge] Loading Swin from {swin_path}...")
    if not load_img_checkpoint(model, swin_path, device):
        print("[Error] Failed to load Swin checkpoint")
        sys.exit(1)

    # 载入 Stage B seq+fusion 权重
    print(f"[Merge] Loading Stage B seq+fusion from {stageb_path}...")
    if not load_stageb_weights(model, stageb_path, device):
        print("[Error] Failed to load Stage B checkpoint")
        sys.exit(1)

    # 读取 label_map
    with open('olhwdb_processed/label_map.json', 'r', encoding='utf-8') as f:
        label_map = json.load(f)

    # 保存合并后的 checkpoint
    ckpt = {
        'model': model.state_dict(),
        'model_type': 'strokeformer',
        'img_backbone': 'swin',
        'seq_d_model': 256, 'seq_nhead': 8, 'seq_layers': 4,
        'fusion_dim': 512, 'dropout': 0.2,
        'num_classes': 7356,
        'label_map': label_map,
        'description': 'Swin 93.01% (img) + Stage B 95.87% (seq+fusion) merged',
    }
    torch.save(ckpt, out_path)
    params = sum(p.numel() for p in model.parameters())
    print(f"[Merge] Saved {params:,} params → {out_path}")

    # 快速验证: 随机输入前向一次
    print("[Merge] Quick sanity check...")
    model.eval()
    with torch.no_grad():
        img = torch.randn(2, 1, 128, 128).to(device)
        seq = torch.randn(2, 768, 8).to(device)
        mask = torch.ones(2, 768, dtype=torch.bool).to(device)
        out = model(img, seq, mask)
        print(f"  Input: img={img.shape}, seq={seq.shape} → Output: {out.shape}")
        print(f"  Logits range: [{out.min().item():.2f}, {out.max().item():.2f}]")
    print("[Merge] Done.")


if __name__ == '__main__':
    main()
