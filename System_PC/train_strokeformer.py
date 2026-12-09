"""
StrokeFormer — 图像+轨迹双分支汉字识别训练脚本 (7356 类)

Image Branch: Swin-Tiny or ResNet18 特征提取
Trajectory Branch: Transformer Encoder (768×8 → d_model)
Fusion: Concat + MLP → 7356 classes

数据对齐: 自动检测并跳过 seq 中多余的样本, 确保图像和轨迹一一对应
"""

import math, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os, sys, json, argparse, time, re, bisect, csv
from glob import glob
from collections import OrderedDict
from datetime import datetime
from tqdm import tqdm
import signal
import atexit


# ==================== 中断续训 ====================

_interrupted = False
_interrupt_state = None  # 保存 checkpoint 所需上下文
_normal_exit = False     # 正常训练结束时不触发 atexit 保存


def _save_interrupt():
    """仅中断时保存 step 级 checkpoint，正常退出跳过"""
    global _interrupt_state, _normal_exit
    if _normal_exit:
        return
    if _interrupt_state is None:
        return
    try:
        ctx = _interrupt_state
        ckpt = {
            'epoch': ctx['epoch'], 'batch': ctx['batch'],
            'model': ctx['model'].state_dict(),
            'optimizer': ctx['optimizer'].state_dict(),
            'scheduler': ctx['scheduler'].state_dict(),
            'scaler': ctx['scaler'].state_dict() if ctx['scaler'] is not None else None,
            'best_acc': ctx['best_acc'], 'num_classes': ctx['num_classes'],
            'label_map': ctx['label_map'],
            'model_type': ctx.get('model_type', 'strokeformer'),
            'img_backbone': ctx.get('img_backbone', ''),
            'seq_d_model': ctx['seq_d_model'], 'seq_nhead': ctx['seq_nhead'],
            'seq_layers': ctx['seq_layers'], 'fusion_dim': ctx['fusion_dim'],
            'args': ctx.get('args', {}),
        }
        ipath = os.path.join(ctx['model_dir'], 'strokeformer_interrupt.pth')
        torch.save(ckpt, ipath)
        print(f"\n[Interrupt] Saved: epoch={ctx['epoch']+1}, batch={ctx['batch']} → {ipath}")
        _interrupt_state = None  # 防止重复保存
    except Exception as e:
        print(f"\n[Interrupt] Save failed: {e}")


atexit.register(_save_interrupt)


def _on_interrupt(signum, frame):
    global _interrupted
    _interrupted = True
    print("\n[Interrupt] Finishing current batch, then saving...")


signal.signal(signal.SIGINT, _on_interrupt)
signal.signal(signal.SIGTERM, _on_interrupt)


# ==================== Dataset ====================

class StrokeFormerDataset(Dataset):
    """双模态数据集: 128×128图像 + 768×8轨迹序列, 自动检测并对齐

    对齐策略: 以图像为基准, 自动检测 seq 中多余的样本并跳过。
    img[idx] 永远对应正确的 seq[seq_pos_for_img(idx)]。
    """

    def __init__(self, img_dir, seq_dir, split='train', augment=False, max_cache=2,
                 extra_seq_positions=None):
        self.img_dir = img_dir
        self.seq_dir = seq_dir
        self.split = split

        # --- 图像索引 ---
        with open(os.path.join(img_dir, split, 'shards.json'), 'r') as f:
            img_meta = json.load(f)
        self.img_shards = img_meta['shards']
        self.img_total = img_meta['total']
        self.img_cum = []
        acc = 0
        for s in self.img_shards:
            acc += s['size']
            self.img_cum.append(acc)

        # --- 序列索引 ---
        seq_index_path = os.path.join(seq_dir, f'{split}_index.json')
        if not os.path.exists(seq_index_path):
            raise FileNotFoundError(f"{seq_index_path} not found. Run build_seq_index first.")
        with open(seq_index_path, 'r') as f:
            seq_idx = json.load(f)
        self.seq_files = seq_idx['files']
        self.seq_cum = seq_idx['cum']
        self.seq_total = seq_idx['total']

        # --- 对齐: 显式跳过 seq 中多余的样本 ---
        # extra_seq_positions: seq split 内位置列表, 表示这些位置是多余的 (img 中没有对应)
        self._extra_seq = sorted(extra_seq_positions or [])
        if self._extra_seq:
            print(f"  [{split}] skipping extra seq at positions: {self._extra_seq}")

        # 数据集长度 = 图像样本数 (基准)
        # seq_total 应 >= img_total + len(extra_seq)
        self.length = self.img_total
        if self.img_total + len(self._extra_seq) != self.seq_total:
            print(f"  [{split}] img={self.img_total:,} seq={self.seq_total:,} "
                  f"extra_seq={len(self._extra_seq)} (diff={self.seq_total - self.img_total - len(self._extra_seq):+d})")

        # --- 数据增强 ---
        import torchvision.transforms as T
        self.aug = T.Compose([
            T.RandomAffine(degrees=3, translate=(0.03, 0.03), scale=(0.95, 1.05),
                           interpolation=T.InterpolationMode.BILINEAR, fill=0),
        ]) if augment else None

        # --- LRU 缓存 ---
        self._cache = OrderedDict()
        self.max_cache = max_cache

    # ---------- 对齐: img_idx → seq_idx ----------

    def _seq_pos(self, img_idx):
        """图像位置 → 序列位置 (跳过 seq 中多余的样本)"""
        s = img_idx
        for p in self._extra_seq:
            if s >= p:
                s += 1
        return s

    # ---------- 对齐验证辅助 ----------

    def _get_img_label(self, pos):
        """快速获取图像标签 (用于对齐验证)"""
        sid = bisect.bisect_right(self.img_cum, pos)
        off = pos - (0 if sid == 0 else self.img_cum[sid - 1])
        ip = self._resolve_img_path(self.img_shards[sid]['path'])
        return int(np.load(ip.replace('_img.npy', '_lbl.npy'), mmap_mode='r')[off])

    def _get_seq_label(self, pos):
        """快速获取序列标签 (用于对齐验证, .npz 不能用 mmap)"""
        sid = bisect.bisect_right(self.seq_cum, pos)
        off = pos - (0 if sid == 0 else self.seq_cum[sid - 1])
        sf = os.path.join(self.seq_dir, self.split, self.seq_files[sid])
        with np.load(sf) as d:
            return int(d['labels'][off])

    # ---------- 数据加载 ----------

    def _resolve_img_path(self, path):
        """解析图像 shard 路径 (同 CASIADataset 逻辑)"""
        if os.path.isabs(path):
            return path
        for base in [os.path.join(self.img_dir, self.split),
                      self.img_dir,
                      os.path.dirname(self.img_dir)]:
            p = os.path.join(base, path)
            if os.path.exists(p):
                return p
        if os.path.exists(path):
            return path
        return path

    def _load_img_shard(self, sid):
        """mmap 加载图像 shard + LRU 缓存"""
        if ('img', sid) in self._cache:
            self._cache.move_to_end(('img', sid))
            return
        ip = self._resolve_img_path(self.img_shards[sid]['path'])
        img = np.load(ip, mmap_mode='r')
        lbl = np.load(ip.replace('_img.npy', '_lbl.npy'), mmap_mode='r')
        self._cache[('img', sid)] = (img, lbl)
        self._cache.move_to_end(('img', sid))
        if len(self._cache) > self.max_cache * 2:
            self._cache.popitem(last=False)

    def _load_seq_shard(self, sid):
        """加载序列 shard 到内存 (.npz 压缩格式, mmap 无效, 直接解压缓存)"""
        if ('seq', sid) in self._cache:
            self._cache.move_to_end(('seq', sid))
            return
        sf = os.path.join(self.seq_dir, self.split, self.seq_files[sid])
        with np.load(sf) as d:
            seq = {
                'xy': d['xy'].astype(np.uint16, copy=False),
                'flags': d['flags'].astype(np.uint8, copy=False),
                'lengths': d['lengths'].astype(np.uint16, copy=False),
                'labels': d['labels'].astype(np.int32, copy=False),
            }
        self._cache[('seq', sid)] = seq
        self._cache.move_to_end(('seq', sid))
        if len(self._cache) > self.max_cache * 2:
            self._cache.popitem(last=False)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # --- 图像 (基准) ---
        i_sid = bisect.bisect_right(self.img_cum, idx)
        i_off = idx - (0 if i_sid == 0 else self.img_cum[i_sid - 1])
        if ('img', i_sid) not in self._cache:
            self._load_img_shard(i_sid)
        img_buf, lbl_buf = self._cache[('img', i_sid)]
        img = torch.from_numpy(img_buf[i_off].astype(np.float32)).unsqueeze(0).mul_(1.0 / 255.0)
        if self.aug is not None:
            img = self.aug(img)
        label = int(lbl_buf[i_off])

        # --- 序列 (通过对齐映射找到正确位置) ---
        seq_pos = self._seq_pos(idx)
        s_sid = bisect.bisect_right(self.seq_cum, seq_pos)
        s_off = seq_pos - (0 if s_sid == 0 else self.seq_cum[s_sid - 1])
        if ('seq', s_sid) not in self._cache:
            self._load_seq_shard(s_sid)
        seq_buf = self._cache[('seq', s_sid)]
        xy = seq_buf['xy'][s_off]
        flags = seq_buf['flags'][s_off]
        length = int(seq_buf['lengths'][s_off])

        # --- 运行时特征计算 (8维) ---
        L = length
        feat = torch.zeros(768, 8, dtype=torch.float32)

        if L > 0:
            # 坐标还原: uint16 / 256 → 0~127 canvas 坐标
            coord = torch.from_numpy(xy[:L].astype(np.float32)) / 256.0
            # 归一化到 -1 ~ 1
            x_norm = coord[:, 0] / 127.0 * 2.0 - 1.0
            y_norm = coord[:, 1] / 127.0 * 2.0 - 1.0

            feat[:L, 0] = x_norm
            feat[:L, 1] = y_norm

            if L >= 2:
                feat[1:L, 2] = x_norm[1:] - x_norm[:-1]
                feat[1:L, 3] = y_norm[1:] - y_norm[:-1]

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

        return img, feat, mask, label


class ShardBatchSampler(Sampler):
    """每个 batch 来自同一个图像 shard, 避免 mmap 随机访问"""

    def __init__(self, dataset, batch_size, drop_last=True, shuffle=True, seed=42,
                 shard_attr='img_shards'):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.shard_ranges = []
        start = 0
        shards = getattr(dataset, shard_attr)
        for s in shards:
            end = min(start + s['size'], dataset.length)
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


# ==================== Model Components ====================

class TrajectoryEncoder(nn.Module):
    """Transformer Encoder 处理 768×8 轨迹序列 → d_model 特征向量

    @param input_dim: 输入特征维度 (默认8: x,y,dx,dy,pen_down,stroke_start,stroke_end,progress)
    @param d_model: Transformer 隐层维度
    @param nhead: 注意力头数
    @param num_layers: Encoder 层数
    @param max_len: 最大序列长度
    @param dropout: Dropout 比率
    """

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
        self.d_model = d_model

    def forward(self, x, mask):
        """
        @param x: (B, L, 8) 轨迹特征
        @param mask: (B, L) True=有效位置
        @return: (B, d_model) 池化后的特征
        """
        B, L, _ = x.shape
        x = self.input_proj(x) + self.pos_embed[:, :L, :]
        # src_key_padding_mask: True = IGNORE (PyTorch convention)
        x = self.encoder(x, src_key_padding_mask=~mask)
        x = self.norm(x)
        # Mean pool over valid positions
        pooled = (x * mask.unsqueeze(-1).float()).sum(dim=1) / mask.sum(dim=1, keepdim=True).float().clamp(min=1)
        return pooled


class ImageEncoderSwin(nn.Module):
    """Swin-Tiny 图像特征提取器 (去掉分类头)

    @param image_size: 输入图像尺寸
    @param patch_size: Patch 大小
    @param window_size: 窗口大小
    @param embed_dim: 嵌入维度
    @param depths: 各 stage 的 Swin block 数
    @param num_heads: 各 stage 的注意力头数
    @param drop_path: Stochastic depth 比率
    """

    def __init__(self, image_size=128, patch_size=4, window_size=8,
                 embed_dim=96, depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24),
                 drop_path=0.1):
        super().__init__()
        from torchvision.models.swin_transformer import SwinTransformer
        self.swin = SwinTransformer(
            patch_size=[patch_size, patch_size],
            window_size=[window_size, window_size],
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            stochastic_depth_prob=drop_path,
            num_classes=1,  # dummy, not used
        )
        # 替换第一层为单通道输入
        old = self.swin.features[0][0]
        self.swin.features[0][0] = nn.Conv2d(1, old.out_channels,
            kernel_size=old.kernel_size, stride=old.stride, padding=old.padding)
        self.feat_dim = embed_dim * (2 ** (len(depths) - 1))  # 768 for Tiny

    def forward(self, x):
        """@param x: (B, 1, 128, 128) @return: (B, feat_dim)"""
        x = self.swin.features(x)           # (B, H/32, W/32, C) channels-last
        x = self.swin.norm(x)               # LayerNorm on C dim
        x = self.swin.permute(x)            # (B, C, H/32, W/32) channels-first
        x = self.swin.avgpool(x)            # (B, C, 1, 1)
        x = self.swin.flatten(x)            # (B, C)
        return x


class ImageEncoderResNet(nn.Module):
    """ResNet18 图像特征提取器 (保留原始字段名, 方便加载 checkpoint)

    @param fast: True=stride=2 快速版, False=stride=1 精确版
    """

    def __init__(self, fast=True):
        super().__init__()
        import torchvision.models as models
        self.resnet = models.resnet18(weights=None)
        stride = 2 if fast else 1
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=stride, padding=1, bias=False)
        self.resnet.maxpool = nn.Identity()
        self.resnet.fc = nn.Identity()  # 去掉分类头
        self.feat_dim = 512

    def forward(self, x):
        """@param x: (B, 1, 128, 128) @return: (B, feat_dim)"""
        return self.resnet(x)


class StrokeFormer(nn.Module):
    """双分支汉字识别模型: 图像编码器 + 轨迹编码器 → 融合分类

    @param num_classes: 类别数 (7356)
    @param img_backbone: 图像骨干 'swin' | 'resnet18'
    @param seq_d_model: 轨迹 Transformer 维度
    @param seq_nhead: 轨迹 Transformer 头数
    @param seq_layers: 轨迹 Transformer 层数
    @param fusion_dim: 融合层隐层维度 (0 = 直接分类)
    @param drop_path: Swin stochastic depth
    @param dropout: 融合层 dropout
    """

    def __init__(self, num_classes=7356, img_backbone='swin',
                 seq_d_model=256, seq_nhead=8, seq_layers=4,
                 fusion_dim=512, drop_path=0.1, dropout=0.2):
        super().__init__()

        # 图像分支
        if img_backbone == 'swin':
            self.img_encoder = ImageEncoderSwin(drop_path=drop_path)
        elif img_backbone == 'resnet18':
            self.img_encoder = ImageEncoderResNet(fast=True)
        else:
            raise ValueError(f"Unknown img_backbone: {img_backbone}")
        self.img_backbone = img_backbone
        img_dim = self.img_encoder.feat_dim

        # 轨迹分支
        self.seq_encoder = TrajectoryEncoder(
            input_dim=8, d_model=seq_d_model, nhead=seq_nhead,
            num_layers=seq_layers, max_len=768, dropout=dropout)
        seq_dim = seq_d_model

        # 融合 + 分类头
        combined_dim = img_dim + seq_dim
        if fusion_dim > 0:
            self.fusion = nn.Sequential(
                nn.Linear(combined_dim, fusion_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(fusion_dim, num_classes),
            )
        else:
            self.fusion = nn.Linear(combined_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, img, seq, mask):
        """
        @param img: (B, 1, 128, 128) 图像
        @param seq: (B, 768, 8) 轨迹特征
        @param mask: (B, 768) True=有效位置
        @return: (B, num_classes) logits
        """
        img_feat = self.img_encoder(img)       # (B, img_dim)
        seq_feat = self.seq_encoder(seq, mask) # (B, seq_dim)
        combined = torch.cat([img_feat, seq_feat], dim=1)
        return self.fusion(combined)


# ==================== Stage B: 预提取特征快训 ====================

class StrokeFormerFeatDataset(Dataset):
    """Stage B 数据集: 预提取的 Swin 图像特征 + 轨迹序列

    图像特征已由 extract_swin_features.py 提取为 fp16 .npy shards,
    顺序与 olhwdb_processed 完全一致。
    """

    def __init__(self, feat_dir, seq_dir, split='train', augment=False, max_cache=2,
                 extra_seq_positions=None):
        self.feat_dir = feat_dir
        self.seq_dir = seq_dir
        self.split = split

        # 图像特征索引
        with open(os.path.join(feat_dir, split, 'shards.json'), 'r') as f:
            feat_meta = json.load(f)
        self.feat_shards = feat_meta['shards']
        self.feat_total = feat_meta['total']
        self.feat_cum = []
        acc = 0
        for s in self.feat_shards:
            acc += s['size']
            self.feat_cum.append(acc)

        # 序列索引
        seq_index_path = os.path.join(seq_dir, f'{split}_index.json')
        with open(seq_index_path, 'r') as f:
            seq_idx = json.load(f)
        self.seq_files = seq_idx['files']
        self.seq_cum = seq_idx['cum']
        self.seq_total = seq_idx['total']

        # 对齐
        self._extra_seq = sorted(extra_seq_positions or [])
        self.length = self.feat_total
        if self.feat_total + len(self._extra_seq) != self.seq_total:
            print(f"  [{split}] feat={self.feat_total:,} seq={self.seq_total:,} "
                  f"extra_seq={len(self._extra_seq)} "
                  f"(diff={self.seq_total - self.feat_total - len(self._extra_seq):+d})")

        # 缓存
        self._cache = OrderedDict()
        self.max_cache = max_cache

    def _seq_pos(self, img_idx):
        s = img_idx
        for p in self._extra_seq:
            if s >= p:
                s += 1
        return s

    def _load_feat_shard(self, sid):
        if ('feat', sid) in self._cache:
            self._cache.move_to_end(('feat', sid))
            return
        fp = os.path.join(self.feat_dir, self.split, self.feat_shards[sid]['path'])
        feat = np.load(fp, mmap_mode='r')
        lbl = np.load(fp.replace('_feat.npy', '_lbl.npy'), mmap_mode='r')
        self._cache[('feat', sid)] = (feat, lbl)
        self._cache.move_to_end(('feat', sid))
        if len(self._cache) > self.max_cache * 2:
            self._cache.popitem(last=False)

    def _load_seq_shard(self, sid):
        if ('seq', sid) in self._cache:
            self._cache.move_to_end(('seq', sid))
            return
        sf = os.path.join(self.seq_dir, self.split, self.seq_files[sid])
        with np.load(sf) as d:
            seq = {
                'xy': d['xy'].astype(np.uint16, copy=False),
                'flags': d['flags'].astype(np.uint8, copy=False),
                'lengths': d['lengths'].astype(np.uint16, copy=False),
                'labels': d['labels'].astype(np.int32, copy=False),
            }
        self._cache[('seq', sid)] = seq
        self._cache.move_to_end(('seq', sid))
        if len(self._cache) > self.max_cache * 2:
            self._cache.popitem(last=False)

    # ---------- 对齐验证辅助 ----------

    def _get_feat_label(self, pos):
        """快速获取特征标签 (用于对齐验证)"""
        sid = bisect.bisect_right(self.feat_cum, pos)
        off = pos - (0 if sid == 0 else self.feat_cum[sid - 1])
        if ('feat', sid) not in self._cache:
            self._load_feat_shard(sid)
        _, lbl = self._cache[('feat', sid)]
        return int(lbl[off])

    def _get_seq_label(self, pos):
        """快速获取序列标签 (用于对齐验证)"""
        sid = bisect.bisect_right(self.seq_cum, pos)
        off = pos - (0 if sid == 0 else self.seq_cum[sid - 1])
        sf = os.path.join(self.seq_dir, self.split, self.seq_files[sid])
        with np.load(sf) as d:
            return int(d['labels'][off])

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # 图像特征 (预提取, float16 → float32)
        i_sid = bisect.bisect_right(self.feat_cum, idx)
        i_off = idx - (0 if i_sid == 0 else self.feat_cum[i_sid - 1])
        if ('feat', i_sid) not in self._cache:
            self._load_feat_shard(i_sid)
        feat_buf, lbl_buf = self._cache[('feat', i_sid)]
        img_feat = torch.from_numpy(feat_buf[i_off].astype(np.float32))
        label = int(lbl_buf[i_off])

        # 轨迹序列 (同上)
        seq_pos = self._seq_pos(idx)
        s_sid = bisect.bisect_right(self.seq_cum, seq_pos)
        s_off = seq_pos - (0 if s_sid == 0 else self.seq_cum[s_sid - 1])
        if ('seq', s_sid) not in self._cache:
            self._load_seq_shard(s_sid)
        seq_buf = self._cache[('seq', s_sid)]
        xy = seq_buf['xy'][s_off]
        flags = seq_buf['flags'][s_off]
        length = int(seq_buf['lengths'][s_off])

        # 运行时特征 (与 StrokeFormerDataset.__getitem__ 完全一致)
        L = length
        feat = torch.zeros(768, 8, dtype=torch.float32)
        if L > 0:
            coord = torch.from_numpy(xy[:L].astype(np.float32)) / 256.0
            x_norm = coord[:, 0] / 127.0 * 2.0 - 1.0
            y_norm = coord[:, 1] / 127.0 * 2.0 - 1.0
            feat[:L, 0] = x_norm
            feat[:L, 1] = y_norm
            if L >= 2:
                feat[1:L, 2] = x_norm[1:] - x_norm[:-1]
                feat[1:L, 3] = y_norm[1:] - y_norm[:-1]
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

        return img_feat, feat, mask, label


class StrokeFormerStageB(nn.Module):
    """Stage B 模型: 预提取图像特征 + 轨迹编码器 → 融合分类 (不含 Swin, 快训)

    @param img_dim: 预提取的图像特征维度 (Swin-Tiny=768)
    @param num_classes: 类别数 (7356)
    @param seq_d_model: 轨迹 Transformer 维度
    @param seq_nhead: 轨迹 Transformer 头数
    @param seq_layers: 轨迹 Transformer 层数
    @param fusion_dim: 融合层隐层维度
    @param dropout: Dropout 比率
    """

    def __init__(self, img_dim=768, num_classes=7356,
                 seq_d_model=256, seq_nhead=8, seq_layers=4,
                 fusion_dim=512, dropout=0.2):
        super().__init__()
        self.seq_encoder = TrajectoryEncoder(
            input_dim=8, d_model=seq_d_model, nhead=seq_nhead,
            num_layers=seq_layers, max_len=768, dropout=dropout)
        seq_dim = seq_d_model

        combined_dim = img_dim + seq_dim
        if fusion_dim > 0:
            self.fusion = nn.Sequential(
                nn.Linear(combined_dim, fusion_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(fusion_dim, num_classes),
            )
        else:
            self.fusion = nn.Linear(combined_dim, num_classes)

    def forward(self, img_feat, seq, mask):
        seq_feat = self.seq_encoder(seq, mask)
        combined = torch.cat([img_feat, seq_feat], dim=1)
        return self.fusion(combined)


def load_stageb_weights(model, ckpt_path, device):
    """Stage C: 从 Stage B checkpoint 加载 seq_encoder + fusion 权重"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src = ckpt['model']
    missing, unexpected = model.load_state_dict(src, strict=False)
    loaded = len(src)
    print(f"[StageC] Loaded {loaded} seq+fusion params from {ckpt_path}")
    if missing:
        img_keys = [k for k in missing if k.startswith('img_encoder.')]
        print(f"[StageC] Missing img_encoder keys: {len(img_keys)} (will load from --img_checkpoint)")
    return loaded > 0


# ==================== Training Utilities ====================

def build_param_groups(model, weight_decay=0.05):
    """排除 LN/bias/pos_embed 的 weight decay"""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (param.ndim == 1 or name.endswith(".bias")
            or "pos_embed" in name or "class_token" in name
            or "ln" in name.lower() or "norm" in name.lower()):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = []
    if decay: groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay: groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def build_param_groups_from_named(named_params, weight_decay=0.05, lr=None):
    """按 name + ndim 排除 LN/bias/pos_embed 的 weight decay, 可选设置 lr"""
    decay, no_decay = [], []
    for name, param in named_params:
        if not param.requires_grad:
            continue
        if (param.ndim == 1 or name.endswith(".bias")
            or "pos_embed" in name or "class_token" in name
            or "ln" in name.lower() or "norm" in name.lower()):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = []
    if decay:
        g = {"params": decay, "weight_decay": weight_decay}
        if lr is not None: g["lr"] = lr
        groups.append(g)
    if no_decay:
        g = {"params": no_decay, "weight_decay": 0.0}
        if lr is not None: g["lr"] = lr
        groups.append(g)
    return groups


def accuracy_count(output, target, topk=(1, 5)):
    """计算 top-k 正确数"""
    with torch.no_grad():
        maxk = max(topk)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        return [correct[:k].reshape(-1).float().sum().item() for k in topk]


def check_resume_compat(args, ckpt):
    """检测 resume 时超参变化, 避免 optimizer/scheduler 状态不兼容导致发散"""
    old = ckpt.get('args', {})
    keys = ['lr', 'img_lr', 'seq_lr', 'fusion_lr',
            'warmup_epochs', 'warmup_steps',
            'batch', 'seq_d_model', 'seq_nhead',
            'seq_layers', 'fusion_dim',
            'img_feat_dir', 'img_backbone']
    changed = []
    for k in keys:
        old_v = old.get(k)
        new_v = getattr(args, k, None)
        if old_v is not None and str(old_v) != str(new_v):
            changed.append((k, old_v, new_v))
    return changed


def _epoch_num(path):
    m = re.search(r'strokeformer_epoch(\d+)\.pth', os.path.basename(path))
    return int(m.group(1)) if m else -1


def load_img_checkpoint(model, ckpt_path, device):
    """从单模态 checkpoint 加载图像分支权重"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src_state = ckpt['model']
    img_state = {}

    if model.img_backbone == 'swin':
        # Swin checkpoint: keys like 'features.0.0.weight', 'features.1.0...', 'norm.weight'
        for k, v in src_state.items():
            if (k.startswith('features.') or k.startswith('norm.')):
                img_state['img_encoder.swin.' + k] = v
    elif model.img_backbone == 'resnet18':
        # ResNet checkpoint: keys like 'conv1.weight', 'bn1.weight', 'layer1...'
        # ImageEncoderResNet uses self.resnet, so mappings go to img_encoder.resnet.*
        # 跳过 fc.* (分类头, 特征提取器不需要)
        for k, v in src_state.items():
            if k.startswith('fc.'):
                continue
            img_state['img_encoder.resnet.' + k] = v

    missing, unexpected = model.load_state_dict(img_state, strict=False)
    loaded = len(img_state)
    print(f"[ImgInit] Loaded {loaded} params from {ckpt_path}")
    if missing:
        print(f"[ImgInit] Missing keys: {len(missing)} (trajectory branch + fusion, expected)")
    return loaded > 0


# ==================== Main Training Loop ====================

def main():
    global _interrupt_state, _interrupted, _normal_exit

    parser = argparse.ArgumentParser(description='StrokeFormer Training')
    parser.add_argument('--img_dir', default='olhwdb_processed')
    parser.add_argument('--seq_dir', default='olhwdb_seq_768')
    parser.add_argument('--img_backbone', default='swin', choices=['swin', 'resnet18'])
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--eval_batch', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max_cache', type=int, default=1)
    parser.add_argument('--eval_every', type=int, default=2)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--warmup_steps', type=int, default=0)
    parser.add_argument('--no_resume', action='store_true')
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--model_dir', type=str, default='')
    parser.add_argument('--comment', type=str, default='strokeformer')
    parser.add_argument('--aug', action='store_true', help='数据增强')
    parser.add_argument('--drop_path', type=float, default=0.1)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--fusion_dim', type=int, default=512, help='融合层隐层维度 (0=直接分类)')
    parser.add_argument('--seq_d_model', type=int, default=256)
    parser.add_argument('--seq_nhead', type=int, default=8)
    parser.add_argument('--seq_layers', type=int, default=4)
    parser.add_argument('--img_checkpoint', type=str, default='', help='预训练图像分支权重')
    parser.add_argument('--freeze_img', action='store_true', help='冻结图像分支 (全程)')
    parser.add_argument('--freeze_img_epochs', type=int, default=0, help='冻结图像分支前N个epoch (0=不冻结)')
    parser.add_argument('--img_lr', type=float, default=0, help='图像分支学习率 (0=使用 --lr)')
    parser.add_argument('--seq_lr', type=float, default=0, help='轨迹分支学习率 (0=使用 --lr)')
    parser.add_argument('--fusion_lr', type=float, default=0, help='融合层学习率 (0=使用 --lr)')
    parser.add_argument('--align_check', type=int, default=5, help='启动时验证N个位置的对齐 (0=跳过)')
    parser.add_argument('--extra_seq_positions', type=str, default='',
                        help='seq split内多余样本位置, 逗号分隔 (例: 3347663)')
    parser.add_argument('--max_steps_per_epoch', type=int, default=0,
                        help='每epoch最多N个batch (0=不限, 用于smoke test)')
    parser.add_argument('--img_feat_dir', type=str, default='',
                        help='预提取 Swin 特征目录 → Stage B 快训模式 (例: olhwdb_swin_feat)')
    parser.add_argument('--seq_checkpoint', type=str, default='',
                        help='Stage B checkpoint, 加载 seq_encoder+fusion 权重到完整模型 → Stage C 微调')
    parser.add_argument('--resume_weights_only', action='store_true',
                        help='只加载模型权重, 不加载 optimizer/scheduler/scaler, 适合换LR微调')
    parser.add_argument('--early_stop_patience', type=int, default=0,
                        help='连续N次eval没提升则停止 (0=关闭), Stage B建议3')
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

    # Label map (复用图像数据集)
    with open(os.path.join(args.img_dir, 'label_map.json'), 'r', encoding='utf-8') as f:
        label_map = json.load(f)
    num_classes = len(label_map['id_to_char'])
    print(f"[Data] {num_classes} classes")

    # 模式判断
    use_feat = bool(args.img_feat_dir)
    use_seq_ckpt = bool(args.seq_checkpoint)

    # 数据集 (会显式跳过 --extra_seq_positions 指定的多余 seq 样本)
    extra_train = [int(x) for x in args.extra_seq_positions.split(',') if x.strip()] if args.extra_seq_positions else None
    extra_test = None

    if use_feat:
        # Stage B: 预提取特征快训
        train_set = StrokeFormerFeatDataset(args.img_feat_dir, args.seq_dir, 'train',
                                             augment=False, max_cache=args.max_cache,
                                             extra_seq_positions=extra_train)
        test_set  = StrokeFormerFeatDataset(args.img_feat_dir, args.seq_dir, 'test',
                                             augment=False, max_cache=args.max_cache,
                                             extra_seq_positions=extra_test)
        print(f"[Data] Stage B (feat): Train={len(train_set):,}, Test={len(test_set):,}")

        # Stage B 对齐验证
        if args.align_check > 0:
            check_pos = [0, len(train_set)//2, len(train_set)-1]
            if extra_train:
                for p in extra_train:
                    check_pos += [p-2, p-1, p, p+1, p+2]
            check_pos = sorted(set(p for p in check_pos if 0 <= p < len(train_set)))
            ok = True
            for pos in check_pos:
                fl = train_set._get_feat_label(pos)
                sp = train_set._seq_pos(pos)
                sl = train_set._get_seq_label(sp)
                if fl != sl:
                    print(f"  [Align] STAGEB MISMATCH feat_pos={pos:,}: feat_label={fl}, seq_label={sl}, seq_pos={sp:,}")
                    ok = False
            if ok:
                print(f"  [Align] StageB: {len(check_pos)} check positions OK")
    else:
        train_set = StrokeFormerDataset(args.img_dir, args.seq_dir, 'train',
                                         augment=args.aug, max_cache=args.max_cache,
                                         extra_seq_positions=extra_train)
        test_set  = StrokeFormerDataset(args.img_dir, args.seq_dir, 'test',
                                         augment=False, max_cache=args.max_cache,
                                         extra_seq_positions=extra_test)
        print(f"[Data] Train: {len(train_set):,}, Test: {len(test_set):,}  Aug: {'ON' if args.aug else 'OFF'}")

        # 启动时对齐验证 (仅原始图像模式)
        if args.align_check > 0:
            n = min(args.align_check, 5)
            ok = True
            for pos in [0, len(train_set)//4, len(train_set)//2, 3*len(train_set)//4, len(train_set)-1][:n]:
                il = train_set._get_img_label(pos)
                sp = train_set._seq_pos(pos)
                sl = train_set._get_seq_label(sp)
                if il != sl:
                    print(f"  [Align] TRAIN MISMATCH at img_pos={pos:,}: img_label={il}, seq_label={sl}")
                    ok = False
            if ok: print(f"  [Align] Train: {n} check positions OK")
            t_ok = True
            for pos in [0, len(test_set)//2, len(test_set)-1]:
                if pos >= len(test_set): continue
                il = test_set._get_img_label(pos)
                sp = test_set._seq_pos(pos)
                sl = test_set._get_seq_label(sp)
                if il != sl:
                    print(f"  [Align] TEST MISMATCH at img_pos={pos:,}: img_label={il}, seq_label={sl}")
                    t_ok = False
            if t_ok: print(f"  [Align] Test: OK")

    ctx = 'spawn' if sys.platform == 'win32' and args.workers > 0 else None
    if use_feat:
        # Stage B: 用 feat_shards 构建 sampler
        train_sampler = ShardBatchSampler(train_set, batch_size=args.batch,
                                           drop_last=True, shuffle=True, seed=42,
                                           shard_attr='feat_shards')
    else:
        train_sampler = ShardBatchSampler(train_set, batch_size=args.batch,
                                           drop_last=True, shuffle=True, seed=42)
    train_loader = DataLoader(train_set, batch_sampler=train_sampler,
                               num_workers=args.workers, pin_memory=(device.type == 'cuda'),
                               prefetch_factor=(2 if args.workers > 0 else None),
                               multiprocessing_context=ctx,
                               persistent_workers=(args.workers > 0))
    test_loader = DataLoader(test_set, batch_size=args.eval_batch, shuffle=False,
                              num_workers=args.workers, pin_memory=(device.type == 'cuda'),
                              multiprocessing_context=ctx)

    # 模型
    if use_feat:
        # Stage B: 不含 Swin, 仅 seq_encoder + fusion
        with open(os.path.join(args.img_feat_dir, 'feat_meta.json'), 'r') as f:
            feat_meta = json.load(f)
        img_dim = feat_meta['feat_dim']
        model = StrokeFormerStageB(
            img_dim=img_dim, num_classes=num_classes,
            seq_d_model=args.seq_d_model, seq_nhead=args.seq_nhead,
            seq_layers=args.seq_layers, fusion_dim=args.fusion_dim,
            dropout=args.dropout,
        ).to(device)
        params = sum(p.numel() for p in model.parameters())
        print(f"[Model] StageB (feat={img_dim}d + TrajEnc d={args.seq_d_model} L={args.seq_layers})")
        print(f"[Model] {params:,} params, all trainable")
    else:
        model = StrokeFormer(
            num_classes=num_classes, img_backbone=args.img_backbone,
            seq_d_model=args.seq_d_model, seq_nhead=args.seq_nhead,
            seq_layers=args.seq_layers, fusion_dim=args.fusion_dim,
            drop_path=args.drop_path, dropout=args.dropout,
        ).to(device)
        params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[Model] StrokeFormer ({args.img_backbone} + TrajEnc d={args.seq_d_model} L={args.seq_layers})")
        print(f"[Model] {params:,} total params, {trainable:,} trainable")

        # Stage C: 从 Stage B checkpoint 加载 seq+fusion
        if use_seq_ckpt:
            if not os.path.exists(args.seq_checkpoint):
                print(f"[Error] seq_checkpoint not found: {args.seq_checkpoint}")
                sys.exit(1)
            load_stageb_weights(model, args.seq_checkpoint, device)

        # 加载预训练图像分支
        if args.img_checkpoint and os.path.exists(args.img_checkpoint):
            load_img_checkpoint(model, args.img_checkpoint, device)

    # 冻结图像分支 (全程 or 前N个epoch) — Stage B 不适用
    if not use_feat:
        if args.freeze_img:
            for name, param in model.named_parameters():
                if name.startswith('img_encoder.'):
                    param.requires_grad = False
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"[Model] Image branch frozen (full), {trainable:,} trainable params")
        elif args.freeze_img_epochs > 0:
            for name, param in model.named_parameters():
                if name.startswith('img_encoder.'):
                    param.requires_grad = False
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"[Model] Image branch frozen for {args.freeze_img_epochs} epochs, {trainable:,} trainable params")

    # AMP
    scaler = torch.amp.GradScaler('cuda') if (not use_bf16) else None
    print(f"[AMP] GradScaler: {scaler is not None}")

    # Loss
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Optimizer — 支持分组件学习率
    img_lr = args.img_lr if args.img_lr > 0 else args.lr
    seq_lr = args.seq_lr if args.seq_lr > 0 else args.lr
    fusion_lr = args.fusion_lr if args.fusion_lr > 0 else args.lr

    if args.img_lr > 0 or args.seq_lr > 0 or args.fusion_lr > 0:
        # 分组件学习率
        img_named, seq_named, fusion_named = [], [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith('img_encoder.'):
                img_named.append((name, param))
            elif name.startswith('seq_encoder.'):
                seq_named.append((name, param))
            else:
                fusion_named.append((name, param))

        param_groups = []
        param_groups += build_param_groups_from_named(img_named, weight_decay=0.05, lr=img_lr)
        param_groups += build_param_groups_from_named(seq_named, weight_decay=0.05, lr=seq_lr)
        param_groups += build_param_groups_from_named(fusion_named, weight_decay=0.05, lr=fusion_lr)
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
        print(f"[Opt] Per-component LR: img={img_lr:.1e}, seq={seq_lr:.1e}, fusion={fusion_lr:.1e}")
        print(f"[Opt]  img_params={len(img_named)}, seq_params={len(seq_named)}, fusion_params={len(fusion_named)}")
    else:
        optimizer = torch.optim.AdamW(
            build_param_groups(model, weight_decay=0.05),
            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0,
        total_iters=args.warmup_epochs) if args.warmup_epochs > 0 else None
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs - args.warmup_epochs)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[s for s in [warmup, cosine] if s is not None],
        milestones=[args.warmup_epochs]) if warmup else cosine

    # 日志 & 模型保存
    model_dir = args.model_dir if args.model_dir else os.path.join(
        os.path.dirname(__file__), 'model_data_strokeformer')
    os.makedirs(model_dir, exist_ok=True)

    run_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    if use_feat:
        tag = f"strokeformer_stageB_b{args.batch}_d{args.seq_d_model}_L{args.seq_layers}"
    else:
        tag = f"strokeformer_{args.img_backbone}_b{args.batch}_d{args.seq_d_model}_L{args.seq_layers}"
    if args.comment:
        tag += f"_{args.comment}"
    log_root = os.path.join('logs', f"{tag}_{run_time}")
    os.makedirs(log_root, exist_ok=True)
    writer = SummaryWriter(log_dir=log_root)

    csv_path = os.path.join(log_root, 'metrics.csv')
    csv_f = open(csv_path, 'w', newline='')
    csv_w = csv.writer(csv_f)
    csv_w.writerow(['epoch', 'loss', 'top1', 'top5', 'lr', 'time_s', 'data_ms', 'gpu_ms', 'imgs_s'])
    print(f"[Log] {log_root}")

    # 断点续训
    start_epoch, best_acc, resume_batch = 0, 0.0, 0
    resume_path = args.resume if args.resume else ''
    if not resume_path and not args.no_resume:
        # 优先检查中断保存的 step 级 checkpoint
        interrupt = os.path.join(model_dir, 'strokeformer_interrupt.pth')
        last = os.path.join(model_dir, 'strokeformer_last.pth')
        if os.path.exists(interrupt):
            resume_path = interrupt
        elif os.path.exists(last):
            resume_path = last
        else:
            ckpts = glob(os.path.join(model_dir, 'strokeformer_epoch*.pth'))
            if ckpts:
                resume_path = max(ckpts, key=_epoch_num)
            elif os.path.exists(os.path.join(model_dir, 'strokeformer.pth')):
                resume_path = os.path.join(model_dir, 'strokeformer.pth')

    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])

        # 跨阶段检查: Stage B checkpoint 不能当 Stage C 训练状态续
        expected_type = 'strokeformer_stageb' if use_feat else 'strokeformer'
        ckpt_type = ckpt.get('model_type', 'unknown')
        stage_mismatch = (ckpt_type != expected_type)

        # 超参变化检测
        changed = check_resume_compat(args, ckpt)

        if args.resume_weights_only:
            # 只加载权重, 不继承训练状态 (适合换LR/换阶段)
            best_acc = ckpt.get('best_acc', 0.0)
            start_epoch = 0
            resume_batch = 0
            if stage_mismatch or changed:
                print(f"[Resume] Weights-only from {resume_path} (model_type={ckpt_type}, stage_mismatch={stage_mismatch})")
            else:
                print(f"[Resume] Weights-only from {resume_path}, best_acc={best_acc:.2f}%")
        elif (changed or stage_mismatch) and not args.resume_weights_only:
            # 拒绝危险续训
            print("[Error] Cannot full-resume with changed params or stage mismatch:")
            print(f"  model_type: ckpt={ckpt_type}, expected={expected_type}")
            for k, old_v, new_v in changed:
                print(f"  {k}: ckpt={old_v} → current={new_v}")
            print("[Error] Use --resume_weights_only or --no_resume instead.")
            sys.exit(1)
        else:
            # 完整续训 (相同参数, 相同阶段)
            start_epoch = ckpt.get('epoch', 0)
            best_acc = ckpt.get('best_acc', 0.0)
            resume_batch = ckpt.get('batch', 0)
            try:
                optimizer.load_state_dict(ckpt['optimizer'])
                scheduler.load_state_dict(ckpt['scheduler'])
            except Exception as e:
                print(f"[Resume] Opt/Sched skip: {e}")
            if scaler is not None and ckpt.get('scaler'):
                scaler.load_state_dict(ckpt['scaler'])
            if resume_batch > 0:
                print(f"[Resume] epoch={start_epoch}, batch={resume_batch}, best_acc={best_acc:.2f}% (step-level)")
                train_sampler.epoch = start_epoch
            else:
                train_sampler.epoch = start_epoch
                print(f"[Resume] epoch={start_epoch}, best_acc={best_acc:.2f}%")

    # 按 step warmup (注意: 与 freeze_img_epochs 互斥, 解冻时不重建 step scheduler)
    use_step_scheduler = args.warmup_steps > 0
    if use_step_scheduler and args.freeze_img_epochs > 0:
        print("[Warn] warmup_steps + freeze_img_epochs are mutually exclusive. Disabling warmup_steps.")
        use_step_scheduler = False
        args.warmup_steps = 0

    if use_step_scheduler:
        warmup_steps = args.warmup_steps
        total_steps = args.epochs * len(train_loader)
        def lr_lambda(step):
            if step < warmup_steps:
                return 0.1 + 0.9 * step / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * progress))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ==================== Training Loop ====================
    img_unfrozen = use_feat or not (args.freeze_img or args.freeze_img_epochs > 0)
    global_step = 0
    no_improve = 0  # early stop 计数器

    for epoch in range(start_epoch, args.epochs):
        # 分阶段训练: 前N个epoch冻结图像分支, 之后自动解冻 (Stage B 跳过)
        if (not use_feat) and (not img_unfrozen) and args.freeze_img_epochs > 0 and epoch >= args.freeze_img_epochs:
            for name, param in model.named_parameters():
                if name.startswith('img_encoder.'):
                    param.requires_grad = True
            img_unfrozen = True
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"[Model] Epoch {epoch+1}: image branch UNFROZEN, {trainable:,} trainable params")
            # Rebuild optimizer (per-component LR)
            if args.img_lr > 0 or args.seq_lr > 0 or args.fusion_lr > 0:
                img_named, seq_named, fusion_named = [], [], []
                for name, param in model.named_parameters():
                    if not param.requires_grad: continue
                    if name.startswith('img_encoder.'): img_named.append((name, param))
                    elif name.startswith('seq_encoder.'): seq_named.append((name, param))
                    else: fusion_named.append((name, param))
                param_groups = []
                param_groups += build_param_groups_from_named(img_named, weight_decay=0.05, lr=img_lr)
                param_groups += build_param_groups_from_named(seq_named, weight_decay=0.05, lr=seq_lr)
                param_groups += build_param_groups_from_named(fusion_named, weight_decay=0.05, lr=fusion_lr)
                optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
                print(f"[Opt] Rebuilt: img={img_lr:.1e} seq={seq_lr:.1e} fusion={fusion_lr:.1e}")
            else:
                optimizer = torch.optim.AdamW(build_param_groups(model, weight_decay=0.05),
                                               lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
            # Rebuild scheduler (warmup_steps 与 freeze 互斥, 这里只用 epoch-level)
            warmup_s = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.1, end_factor=1.0,
                total_iters=max(1, args.warmup_epochs - epoch)) if args.warmup_epochs > epoch else None
            cosine_s = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - max(epoch, args.warmup_epochs))
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[s for s in [warmup_s, cosine_s] if s is not None],
                milestones=[max(0, args.warmup_epochs - epoch)]) if warmup_s else cosine_s

        model.train()
        total_loss, batches, skipped = 0.0, 0, 0
        data_ms, gpu_ms = 0.0, 0.0
        t0 = time.time()
        t_gpu_end = t0

        pbar = tqdm(train_loader, desc=f"E{epoch+1:2d}/{args.epochs}", ncols=100)
        for i, (img, seq, mask, y) in enumerate(pbar):
            # Step 级续训: 跳过已跑过的 batch
            if resume_batch > 0 and i < resume_batch:
                if i == resume_batch - 1:
                    print(f"\n[Resume] Skipped {resume_batch} batches, continuing from batch {resume_batch}")
                continue

            t_data = time.time()
            data_ms += (t_data - t_gpu_end) * 1000.0
            img = img.to(device, non_blocking=True)
            seq = seq.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', dtype=amp_dtype):
                out = model(img, seq, mask)
                loss = criterion(out, y)

            if not torch.isfinite(loss):
                skipped += 1
                if skipped <= 3:
                    print(f"[Warn] NaN loss at batch {batches}, skip")
                continue

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 0.5, error_if_nonfinite=False)
                if not torch.isfinite(grad_norm):
                    scaler.update()
                    continue
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 0.5, error_if_nonfinite=False)
                if not torch.isfinite(grad_norm):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                optimizer.step()

            total_loss += loss.item()
            batches += 1
            pbar.set_postfix(loss=f"{loss.item():.3f}")
            t_gpu_end = time.time()
            gpu_ms += (t_gpu_end - t_data) * 1000.0

            # 中断续训: 每 batch 更新上下文 (用 i+1 即 epoch 内绝对 batch 位置)
            _interrupt_state = {
                'epoch': epoch, 'batch': i + 1,
                'model': model, 'optimizer': optimizer, 'scheduler': scheduler,
                'scaler': scaler, 'best_acc': best_acc, 'num_classes': num_classes,
                'label_map': label_map, 'img_backbone': args.img_backbone,
                'seq_d_model': args.seq_d_model, 'seq_nhead': args.seq_nhead,
                'seq_layers': args.seq_layers, 'fusion_dim': args.fusion_dim,
                'model_dir': model_dir,
                'model_type': 'strokeformer_stageb' if use_feat else 'strokeformer',
                'args': vars(args),
            }
            if _interrupted:
                _save_interrupt()
                sys.exit(0)

            if use_step_scheduler:
                scheduler.step()

            if batches % 20 == 0:
                avg_data = data_ms / batches
                avg_gpu = gpu_ms / batches
                imgs_s = batches * args.batch / (time.time() - t0)
                writer.add_scalar('Step/loss', loss.item(),
                                  epoch * len(train_loader) + batches)

            # Smoke test: 限制每 epoch 的 batch 数
            if args.max_steps_per_epoch > 0 and batches >= args.max_steps_per_epoch:
                break

        # Step 级续训只作用于第一个 epoch, 后续正常
        resume_batch = 0

        if not use_step_scheduler:
            scheduler.step()

        if skipped > 100:
            print(f"[Error] Too many skipped batches: {skipped}. Stop.")
            break

        train_time = time.time() - t0

        # 评估
        do_eval = ((epoch + 1) % args.eval_every == 0) or (epoch + 1 == args.epochs)
        top1, top5 = 0.0, 0.0
        if do_eval:
            print(f"[Eval] Running full test set ({len(test_set):,} samples)...")
            model.eval()
            c1, c5, total = 0.0, 0.0, 0
            with torch.no_grad():
                for img, seq, mask, y in tqdm(test_loader, desc="Eval", ncols=100):
                    if _interrupted:
                        _save_interrupt()
                        sys.exit(0)
                    img = img.to(device, non_blocking=True)
                    seq = seq.to(device, non_blocking=True)
                    mask = mask.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    with torch.amp.autocast('cuda', dtype=amp_dtype):
                        out = model(img, seq, mask)
                    a1, a5 = accuracy_count(out, y, topk=(1, 5))
                    c1 += a1
                    c5 += a5
                    total += y.size(0)
            top1 = 100.0 * c1 / total
            top5 = 100.0 * c5 / total
            model.train()

        avg_loss = total_loss / max(batches, 1)
        avg_data = data_ms / max(batches, 1)
        avg_gpu = gpu_ms / max(batches, 1)
        imgs_s = batches * args.batch / train_time if train_time > 0 else 0

        writer.add_scalar('Epoch/loss', avg_loss, epoch + 1)
        writer.add_scalar('Epoch/lr', optimizer.param_groups[0]['lr'], epoch + 1)
        if do_eval:
            writer.add_scalar('Epoch/top1', top1, epoch + 1)
            writer.add_scalar('Epoch/top5', top5, epoch + 1)

        csv_w.writerow([epoch + 1, avg_loss,
                        f'{top1:.2f}' if do_eval else '',
                        f'{top5:.2f}' if do_eval else '',
                        optimizer.param_groups[0]['lr'], train_time, avg_data, avg_gpu, imgs_s])
        csv_f.flush()

        is_best = do_eval and (top1 > best_acc)

        # 更新 best_acc, 标记 early stop
        if is_best:
            best_acc = top1

        should_stop = False
        if do_eval:
            if is_best:
                no_improve = 0
            else:
                no_improve += 1
            if args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
                print(f"[EarlyStop] No improvement for {no_improve} evals (patience={args.early_stop_patience}). Stop.")
                should_stop = True

        print(f"Epoch {epoch+1:3d}: loss={avg_loss:.4f}  top1={top1:.2f}%  top5={top5:.2f}%  "
              f"lr={optimizer.param_groups[0]['lr']:.6f}  time={train_time:.0f}s"
              f"{' *BEST*' if is_best else ''}{' (eval)' if do_eval else ''}")

        # 保存 checkpoint
        ckpt = {
            'epoch': epoch + 1, 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict() if scaler is not None else None,
            'best_acc': best_acc, 'num_classes': num_classes, 'label_map': label_map,
            'model_type': 'strokeformer_stageb' if use_feat else 'strokeformer',
            'img_backbone': args.img_backbone,
            'seq_d_model': args.seq_d_model, 'seq_nhead': args.seq_nhead,
            'seq_layers': args.seq_layers, 'fusion_dim': args.fusion_dim,
            'args': vars(args),
        }
        if is_best:
            torch.save(ckpt, os.path.join(model_dir, 'strokeformer.pth'))
            print(f"  Saved best: {best_acc:.2f}%")
        torch.save(ckpt, os.path.join(model_dir, 'strokeformer_last.pth'))
        # 完整跑完一个 epoch 后清理旧 interrupt, 避免下次误优先续训
        int_path = os.path.join(model_dir, 'strokeformer_interrupt.pth')
        if os.path.exists(int_path):
            os.remove(int_path)
        if (epoch + 1) % 10 == 0:
            torch.save(ckpt, os.path.join(model_dir, f'strokeformer_epoch{epoch+1}.pth'))

        if should_stop:
            break

    # 正常结束: 删除中断 checkpoint, 防止下次误续训
    _normal_exit = True
    _interrupt_state = None
    int_path = os.path.join(model_dir, 'strokeformer_interrupt.pth')
    if os.path.exists(int_path):
        os.remove(int_path)

    print(f"\nFinished. Best Top-1: {best_acc:.2f}%")
    print(f"Model: {model_dir}/strokeformer.pth")
    writer.close()
    csv_f.close()


if __name__ == '__main__':
    main()
