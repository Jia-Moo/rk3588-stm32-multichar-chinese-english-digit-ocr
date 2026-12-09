"""
CASIA 汉字识别模型封装 (ResNet18 / ViT / Swin / StrokeFormer, 7356类)
需要先训练模型并导出权重文件

使用方法:
  from hanzi_model import HanziRecognizer
  model = HanziRecognizer("model_data/hanzi_resnet18.pth")

  # 图像模型
  pred_ids, chars, confs = model.predict(image_128x128)

  # 双分支模型 (图像+轨迹)
  feat, mask, n = points_to_seq_features(traj_points)
  pred_ids, chars, confs = model.predict_with_traj(image_128x128, feat, mask)
"""

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import os


# ==================== 轨迹特征提取 ====================

def _resample_strokes(strokes, max_len):
    """超过 max_len 时按每笔路径长度全局分配采样点, 每笔至少1点"""
    total_pts = sum(len(s) for s in strokes)
    if total_pts <= max_len:
        return strokes

    def _path_len(stroke):
        if len(stroke) < 2:
            return 1.0
        a = np.asarray(stroke, dtype=np.float32)
        d = np.diff(a, axis=0)
        return float(np.sqrt((d * d).sum(axis=1)).sum()) + 1e-6

    lens = np.array([_path_len(s) for s in strokes], dtype=np.float64)
    w = lens / lens.sum()
    alloc = np.ones(len(strokes), dtype=np.int32)
    remain = max_len - len(strokes)
    if remain > 0:
        extra = np.floor(w * remain).astype(np.int32)
        alloc += extra
        while alloc.sum() < max_len:
            i = np.argmax(w - extra / max(1, remain))
            alloc[i] += 1
            extra[i] += 1

    new_strokes = []
    for s, n in zip(strokes, alloc):
        if len(s) <= n:
            new_strokes.append(s)
        else:
            # 按路径长度均匀重采样
            pts = np.asarray(s, dtype=np.float32)
            dx = np.diff(pts[:, 0])
            dy = np.diff(pts[:, 1])
            seg_len = np.sqrt(dx * dx + dy * dy)
            cumlen = np.concatenate([[0], np.cumsum(seg_len)])
            total = cumlen[-1]
            if total == 0:
                new_strokes.append(s[:n])
            else:
                sample_pos = np.linspace(0, total, n)
                indices = np.clip(np.searchsorted(cumlen, sample_pos, side='right') - 1, 0, len(s) - 1)
                new_strokes.append([s[i] for i in indices.tolist()])
    return new_strokes


def points_to_seq_features(points, max_len=768, canvas=128):
    """
    将 STM32 轨迹点转换为 8 维特征序列 (对齐训练数据格式)

    @param points: [(x, y, pen_state), ...]  pen_state: 1=按下, 0=抬笔
    @param max_len: 最大序列长度
    @param canvas: 画布尺寸
    @return: feat (max_len, 8) float32, mask (max_len,) bool, length int
    """
    # 提取笔画
    strokes, cur = [], []
    for x, y, pen in points:
        if pen == 1:
            cur.append((x, y))
        elif cur:
            strokes.append(cur)
            cur = []
    if cur:
        strokes.append(cur)
    if not strokes:
        return (np.zeros((max_len, 8), dtype=np.float32),
                np.zeros(max_len, dtype=bool), 0)

    # 全局 bbox 归一化 (与 prepare_olhwdb_seq.py 完全一致)
    all_pts = [p for s in strokes for p in s]
    xs, ys = [p[0] for p in all_pts], [p[1] for p in all_pts]
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    bw, bh = max(1, xmax - xmin), max(1, ymax - ymin)
    tg = int(canvas * 0.86)
    sc = tg / max(bw, bh)
    ox = int((canvas - bw * sc) / 2)
    oy = int((canvas - bh * sc) / 2)
    sf = sc * 256.0  # uint16 scale

    # 全局重采样
    strokes = _resample_strokes(strokes, max_len)

    # 统计总点数 (用于 progress 归一化, 对齐训练: linspace(0, 1, L))
    total_points = sum(len(s) for s in strokes)
    total_points = min(total_points, max_len)

    # 构建特征
    feat = np.zeros((max_len, 8), dtype=np.float32)
    mask_arr = np.zeros(max_len, dtype=bool)
    pos = 0

    for stroke in strokes:
        for pi, (x, y) in enumerate(stroke):
            if pos >= max_len:
                break
            # uint16-scale 归一化坐标
            qx = (x - xmin) * sf + ox * 256
            qy = (y - ymin) * sf + oy * 256
            feat[pos, 0] = min(qx, 65535.0) / 256.0 / 127.0 * 2.0 - 1.0   # x_norm [-1,1]
            feat[pos, 1] = min(qy, 65535.0) / 256.0 / 127.0 * 2.0 - 1.0   # y_norm [-1,1]

            # dx, dy
            if pos > 0 and mask_arr[pos - 1]:
                feat[pos, 2] = feat[pos, 0] - feat[pos - 1, 0]
                feat[pos, 3] = feat[pos, 1] - feat[pos - 1, 1]

            # flags
            feat[pos, 4] = 1.0                 # pen_down
            if pi == 0:
                feat[pos, 5] = 1.0             # stroke_start
            if pi == len(stroke) - 1:
                feat[pos, 6] = 1.0             # stroke_end

            # progress: 对齐训练 linspace(0, 1, L)
            feat[pos, 7] = pos / max(1, total_points - 1) if total_points > 1 else 0.0
            mask_arr[pos] = True
            pos += 1

    return feat, mask_arr, pos


# ==================== 图像模型 ====================

class HanziResNet18(nn.Module):
    """ResNet18 适配单通道 128×128 输入，7356 类输出"""

    def __init__(self, num_classes=7356):
        super().__init__()
        self.model = models.resnet18(weights=None)
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=3,
                                      stride=2, padding=1, bias=False)
        self.model.maxpool = nn.Identity()
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)


class HanziTransformer(nn.Module):
    """ViT-Base 适配单通道 128×128 输入，7356 类输出"""

    def __init__(self, num_classes=7356, image_size=128, patch_size=16,
                 dim=768, depth=12, heads=12, mlp_dim=3072):
        super().__init__()
        from torchvision.models.vision_transformer import VisionTransformer
        self.model = VisionTransformer(
            image_size=image_size, patch_size=patch_size,
            num_layers=depth, num_heads=heads,
            hidden_dim=dim, mlp_dim=mlp_dim,
            num_classes=num_classes,
        )
        self.model.conv_proj = nn.Conv2d(1, dim, kernel_size=patch_size,
                                          stride=patch_size, bias=True)

    def forward(self, x):
        return self.model(x)


class HanziSwin(nn.Module):
    """Swin-Tiny 适配单通道 128×128 输入，7356 类输出"""

    def __init__(self, num_classes=7356, image_size=128, patch_size=4, window_size=8,
                 embed_dim=96, depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24)):
        super().__init__()
        from torchvision.models.swin_transformer import SwinTransformer
        self.model = SwinTransformer(
            patch_size=[patch_size, patch_size],
            window_size=[window_size, window_size],
            embed_dim=embed_dim, depths=depths, num_heads=num_heads,
            num_classes=num_classes,
        )
        old = self.model.features[0][0]
        self.model.features[0][0] = nn.Conv2d(1, old.out_channels,
            kernel_size=old.kernel_size, stride=old.stride, padding=old.padding)

    def forward(self, x):
        return self.model(x)


# ==================== StrokeFormer 双分支模型 ====================

class TrajectoryEncoder(nn.Module):
    """Transformer Encoder 处理轨迹序列 → 特征向量"""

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
        B, L, _ = x.shape
        x = self.input_proj(x) + self.pos_embed[:, :L, :]
        x = self.encoder(x, src_key_padding_mask=~mask)
        x = self.norm(x)
        pooled = (x * mask.unsqueeze(-1).float()).sum(dim=1) / mask.sum(dim=1, keepdim=True).float().clamp(min=1)
        return pooled


class ImageEncoderSwin(nn.Module):
    """Swin-Tiny 图像特征提取器 (去掉分类头)"""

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
        self.feat_dim = embed_dim * (2 ** (len(depths) - 1))

    def forward(self, x):
        x = self.swin.features(x)     # (B, H/32, W/32, C) channels-last
        x = self.swin.norm(x)         # LayerNorm on C dim
        x = self.swin.permute(x)      # (B, C, H/32, W/32) channels-first
        x = self.swin.avgpool(x)      # (B, C, 1, 1)
        x = self.swin.flatten(x)      # (B, C)
        return x


class ImageEncoderResNet(nn.Module):
    """ResNet18 图像特征提取器 (去掉分类头)"""

    def __init__(self, fast=True):
        super().__init__()
        resnet = models.resnet18(weights=None)
        stride = 2 if fast else 1
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=stride, padding=1, bias=False)
        resnet.maxpool = nn.Identity()
        self.backbone = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
            resnet.avgpool)
        self.feat_dim = resnet.fc.in_features

    def forward(self, x):
        return self.backbone(x).flatten(1)


class StrokeFormer(nn.Module):
    """图像+轨迹双分支汉字识别模型"""

    def __init__(self, num_classes=7356, img_backbone='swin',
                 seq_d_model=256, seq_nhead=8, seq_layers=4,
                 fusion_dim=512, drop_path=0.0, dropout=0.1):
        super().__init__()
        self.img_backbone = img_backbone

        if img_backbone == 'swin':
            self.img_encoder = ImageEncoderSwin(drop_path=drop_path)
        elif img_backbone == 'resnet18':
            self.img_encoder = ImageEncoderResNet(fast=True)
        else:
            raise ValueError(f"Unknown img_backbone: {img_backbone}")
        img_dim = self.img_encoder.feat_dim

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

    def forward(self, img, seq, mask):
        img_feat = self.img_encoder(img)
        seq_feat = self.seq_encoder(seq, mask)
        combined = torch.cat([img_feat, seq_feat], dim=1)
        return self.fusion(combined)


class HanziTrajOnly(nn.Module):
    """纯轨迹分类模型 (消融实验, 76.43%)"""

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
        return self.classifier(self.encoder(seq, mask))


# ==================== 识别器封装 ====================

class HanziRecognizer:
    """汉字识别器 (支持 ResNet18 / ViT / Swin / StrokeFormer)"""

    def __init__(self, model_path: str, label_map_path: str = None, model_type: str = 'auto'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_classes = 7356
        self.model = None
        self.label_map = {}
        self.id_to_char = {}
        self.model_type = model_type

        if os.path.exists(model_path):
            self._load_model(model_path)

        if label_map_path and os.path.exists(label_map_path):
            self._load_label_map(label_map_path)

    def _load_model(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.num_classes = ckpt.get('num_classes', 7356)
        mt = self.model_type if self.model_type != 'auto' else ckpt.get('model_type', 'resnet18')
        self.model_type = mt

        if mt == 'vit':
            self.model = HanziTransformer(self.num_classes).to(self.device)
        elif mt == 'swin':
            self.model = HanziSwin(self.num_classes).to(self.device)
        elif mt == 'strokeformer':
            ib = ckpt.get('img_backbone', 'swin')
            self.model = StrokeFormer(
                num_classes=self.num_classes,
                img_backbone=ib,
                seq_d_model=ckpt.get('seq_d_model', 256),
                seq_nhead=ckpt.get('seq_nhead', 8),
                seq_layers=ckpt.get('seq_layers', 4),
                fusion_dim=ckpt.get('fusion_dim', 512),
            ).to(self.device)
        elif mt == 'traj_only':
            self.model = HanziTrajOnly(
                num_classes=self.num_classes,
                d_model=ckpt.get('args', {}).get('seq_d_model', 256),
                nhead=ckpt.get('args', {}).get('seq_nhead', 8),
                num_layers=ckpt.get('args', {}).get('seq_layers', 4),
                fusion_dim=ckpt.get('args', {}).get('fusion_dim', 512),
                dropout=ckpt.get('args', {}).get('dropout', 0.2),
            ).to(self.device)
        else:
            self.model = HanziResNet18(self.num_classes).to(self.device)

        if mt in ('strokeformer', 'traj_only'):
            self.model.load_state_dict(ckpt['model'])
        else:
            state = {f'model.{k}': v for k, v in ckpt['model'].items()}
            self.model.load_state_dict(state)
        self.model.eval()
        print(f"[HanziModel] {self.model_type} model, {self.num_classes} classes")

        if 'label_map' in ckpt:
            self.id_to_char = {i: c for i, c in enumerate(ckpt['label_map']['id_to_char'])}
        print(f"[HanziModel] {self.num_classes} classes, device={self.device}")

    def _load_label_map(self, path):
        import json
        with open(path, 'r', encoding='utf-8') as f:
            lm = json.load(f)
        id_to_char = lm['id_to_char']
        if isinstance(id_to_char, list):
            self.id_to_char = {i: c for i, c in enumerate(id_to_char)}
        else:
            self.id_to_char = {int(i): c for i, c in id_to_char.items()}

    def predict(self, image: np.ndarray, top_k: int = 5):
        """
        推理单张图像 (仅图像模型)

        @param image: (128, 128) uint8/float array
        @param top_k: 返回前 K 个候选
        @return: codepoints, chars, confidences
        """
        if self.model is None:
            return [], [], []
        if self.model_type == 'strokeformer':
            raise RuntimeError(
                "StrokeFormer requires trajectory input. Use predict_with_traj().")

        img = image.astype(np.float32) / 255.0
        tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)

        top_probs, top_indices = torch.topk(probs, min(top_k, self.num_classes), dim=1)
        indices = top_indices[0].cpu().numpy()
        confidences = top_probs[0].cpu().numpy()

        chars = []
        for idx in indices:
            if idx in self.id_to_char:
                chars.append(self.id_to_char[idx])
            else:
                chars.append(f"ID:{idx}")

        return indices.tolist(), chars, confidences.tolist()

    def predict_with_traj(self, image: np.ndarray,
                           seq_feat: np.ndarray, seq_mask: np.ndarray,
                           top_k: int = 5):
        """
        双分支推理 (StrokeFormer 专用)

        @param image: (128, 128) uint8/float array
        @param seq_feat: (768, 8) float32 轨迹特征
        @param seq_mask: (768,) bool 有效位置 mask
        @param top_k: 返回前 K 个候选
        @return: codepoints, chars, confidences
        """
        if self.model is None:
            return [], [], []
        if self.model_type not in ('strokeformer', 'traj_only'):
            # 回退到纯图像推理
            return self.predict(image, top_k)

        seq_t = torch.from_numpy(seq_feat).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(seq_mask).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if self.model_type == 'traj_only':
                logits = self.model(seq_t, mask_t)
            else:
                img = image.astype(np.float32) / 255.0
                img_t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(self.device)
                logits = self.model(img_t, seq_t, mask_t)
            probs = torch.softmax(logits, dim=1)

        top_probs, top_indices = torch.topk(probs, min(top_k, self.num_classes), dim=1)
        indices = top_indices[0].cpu().numpy()
        confidences = top_probs[0].cpu().numpy()

        chars = []
        for idx in indices:
            if idx in self.id_to_char:
                chars.append(self.id_to_char[idx])
            else:
                chars.append(f"ID:{idx}")

        return indices.tolist(), chars, confidences.tolist()

    def is_loaded(self) -> bool:
        return self.model is not None
