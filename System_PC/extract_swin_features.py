"""
Stage A: 用已训 Swin-Tiny 提取全量图像特征 (float16)
输出: olhwdb_swin_feat/{train,test}/feat_XXXXX.npy + lbl_XXXXX.npy + shards.json
"""

import torch
import torch.nn as nn
import numpy as np
import os, sys, json, argparse, time
from tqdm import tqdm


class ImageEncoderSwin(nn.Module):
    """Swin-Tiny 特征提取器 (同 train_strokeformer.py)"""

    def __init__(self, image_size=128, patch_size=4, window_size=8,
                 embed_dim=96, depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24),
                 drop_path=0.0):
        super().__init__()
        from torchvision.models.swin_transformer import SwinTransformer
        self.swin = SwinTransformer(
            patch_size=[patch_size, patch_size],
            window_size=[window_size, window_size],
            embed_dim=embed_dim, depths=depths, num_heads=num_heads,
            stochastic_depth_prob=drop_path, num_classes=1)
        old = self.swin.features[0][0]
        self.swin.features[0][0] = nn.Conv2d(1, old.out_channels,
            kernel_size=old.kernel_size, stride=old.stride, padding=old.padding)
        self.swin.head = nn.Identity()  # 去掉分类头, strict=False 兜底
        self.feat_dim = embed_dim * (2 ** (len(depths) - 1))

    def forward(self, x):
        x = self.swin.features(x)
        x = self.swin.norm(x)
        x = self.swin.permute(x)
        x = self.swin.avgpool(x)
        x = self.swin.flatten(x)
        return x


def resolve_img_path(img_dir, split, path):
    """解析图像 shard 路径 (多 fallback, 避免路径拼接错误)"""
    if os.path.isabs(path) and os.path.exists(path):
        return path
    candidates = [
        os.path.join(img_dir, split, path),
        os.path.join(img_dir, path),
        path,
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Cannot resolve shard path: {path} (img_dir={img_dir}, split={split})")


def load_swin_encoder(ckpt_path, device='cuda'):
    """从 Swin checkpoint 加载图像编码器"""
    model = ImageEncoderSwin(drop_path=0.0).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src_state = ckpt['model']
    img_state = {}
    for k, v in src_state.items():
        if k.startswith('features.') or k.startswith('norm.'):
            img_state['swin.' + k] = v
    missing, unexpected = model.load_state_dict(img_state, strict=False)
    if unexpected:
        print(f"[Encoder] Unexpected keys (ignored): {[k for k in unexpected if 'head' in k]}")
    print(f"[Encoder] Loaded {len(img_state)} Swin params from {ckpt_path}")
    model.eval()
    return model


def extract_shard(model, img_path, lbl_path, out_feat_path, out_lbl_path,
                  device='cuda', batch_size=256):
    """提取一个 shard 的特征并保存"""
    img = np.load(img_path, mmap_mode='r')  # (N, 128, 128) uint8
    lbl = np.load(lbl_path, mmap_mode='r')  # (N,) int32
    N = img.shape[0]

    feats = np.zeros((N, model.feat_dim), dtype=np.float16)

    with torch.inference_mode():
        for i in range(0, N, batch_size):
            end = min(i + batch_size, N)
            batch = torch.from_numpy(img[i:end].astype(np.float32)).unsqueeze(1).to(device).mul_(1.0 / 255.0)
            f = model(batch)
            feats[i:end] = f.half().cpu().numpy()

    np.save(out_feat_path, feats)
    np.save(out_lbl_path, lbl[:].astype(np.int32))
    return N


def main():
    parser = argparse.ArgumentParser(description='Extract Swin-Tiny image features')
    parser.add_argument('--img_dir', default='olhwdb_processed')
    parser.add_argument('--out_dir', default='olhwdb_swin_feat')
    parser.add_argument('--swin_checkpoint', default='model_data_swin/hanzi_swin.pth')
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--max_shards', type=int, default=0, help='只处理前N个shard (0=全部, 用于测试)')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"[Device] {device}")

    model = load_swin_encoder(args.swin_checkpoint, device)

    for split in ['train', 'test']:
        shard_json = os.path.join(args.img_dir, split, 'shards.json')
        with open(shard_json, 'r') as f:
            meta = json.load(f)

        out_split = os.path.join(args.out_dir, split)
        os.makedirs(out_split, exist_ok=True)

        new_shards = []
        total = 0
        t0 = time.time()

        shards = meta['shards']
        if args.max_shards > 0:
            shards = shards[:args.max_shards]
            print(f"[{split}] Limited to {len(shards)}/{len(meta['shards'])} shards")

        pbar = tqdm(shards, desc=f"Extract {split}")
        for s in pbar:
            img_path = resolve_img_path(args.img_dir, split, s['path'])
            lbl_path = img_path.replace('_img.npy', '_lbl.npy')

            feat_name = os.path.basename(s['path']).replace('_img', '_feat')
            feat_path = os.path.join(out_split, feat_name)
            lbl_out = os.path.join(out_split, os.path.basename(lbl_path))

            n = extract_shard(model, img_path, lbl_path, feat_path, lbl_out,
                              device=device, batch_size=args.batch)
            total += n
            new_shards.append({'path': feat_name, 'size': n})
            pbar.set_postfix(total=f"{total:,}")

        # 写入 shards.json (格式对齐 olhwdb_processed)
        out_meta = {'total': total, 'shards': new_shards}
        with open(os.path.join(out_split, 'shards.json'), 'w') as f:
            json.dump(out_meta, f)

        elapsed = time.time() - t0
        print(f"[{split}] {total:,} samples, {len(new_shards)} shards, "
              f"{elapsed:.0f}s ({elapsed/60:.1f}min)")

    # 元信息
    feat_meta = {'feat_dim': model.feat_dim, 'dtype': 'float16', 'image_size': 128}
    with open(os.path.join(args.out_dir, 'feat_meta.json'), 'w') as f:
        json.dump(feat_meta, f)
    print(f"\n[Done] Features saved to {args.out_dir}/")
    print(f"  dim={feat_meta['feat_dim']}, dtype={feat_meta['dtype']}")


if __name__ == '__main__':
    main()
