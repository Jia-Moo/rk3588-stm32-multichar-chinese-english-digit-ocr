"""
YOLO 训练数据合成 v1: 从 OLHWDB 单字图拼成多字手写图, 自动生成 bbox 标签
输出: yolo_hanzi_dataset/images/ + labels/ (YOLO 格式)
背景=黑底白字, 字符不重叠, 缓存 mmap 加速
"""

import numpy as np
import cv2
import os, json, argparse, random
from collections import OrderedDict
from tqdm import tqdm


# ==================== CharImagePool ====================

class CharImagePool:
    """单字图随机抽样池 (shards.json 只读一次, mmap 缓存)"""

    def __init__(self, img_dir, split='train', max_cache=6):
        self.img_dir = img_dir
        self.split = split
        self.cache = OrderedDict()
        self.max_cache = max_cache

        meta_path = os.path.join(img_dir, split, 'shards.json')
        with open(meta_path, 'r') as f:
            self.meta = json.load(f)

        self.shards = self.meta['shards']
        self.total = self.meta['total']

        self.cum = []
        acc = 0
        for s in self.shards:
            acc += s['size']
            self.cum.append(acc)

    def _resolve_path(self, p):
        candidates = [
            p,
            os.path.join(self.img_dir, self.split, os.path.basename(p)),
            os.path.join(self.img_dir, os.path.basename(p)),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        raise FileNotFoundError(f"Shard not found: {p}")

    def _load_shard(self, sid):
        if sid in self.cache:
            self.cache.move_to_end(sid)
            return self.cache[sid]

        s = self.shards[sid]
        ip = self._resolve_path(s['path'])
        lp = ip.replace('_img.npy', '_lbl.npy')
        self.cache[sid] = {
            'img': np.load(ip, mmap_mode='r'),
            'lbl': np.load(lp, mmap_mode='r'),
        }
        self.cache.move_to_end(sid)
        if len(self.cache) > self.max_cache:
            self.cache.popitem(last=False)
        return self.cache[sid]

    def random_char(self):
        idx = random.randint(0, self.total - 1)
        sid = int(np.searchsorted(self.cum, idx, side='right'))
        off = idx - (0 if sid == 0 else self.cum[sid - 1])
        shard = self._load_shard(sid)
        return shard['img'][off].astype(np.uint8), int(shard['lbl'][off])


# ==================== Image Synthesis ====================

def get_char_bbox(char_img):
    mask = (char_img > 30).astype(np.uint8)
    coords = cv2.findNonZero(mask)
    if coords is None:
        return None
    return cv2.boundingRect(coords)


def place_char(canvas, char_img, x, y, scale, rotation):
    H, W = canvas.shape
    h, w = char_img.shape
    new_w = max(8, int(w * scale))
    new_h = max(8, int(h * scale))

    scaled = cv2.resize(char_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if abs(rotation) > 0.3:
        M = cv2.getRotationMatrix2D((new_w / 2, new_h / 2), rotation, 1.0)
        scaled = cv2.warpAffine(scaled, M, (new_w, new_h),
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 随机粗细变化
    r = random.random()
    if r < 0.2:
        scaled = cv2.dilate(scaled, np.ones((2, 2), np.uint8), iterations=1)
    elif r < 0.35:
        scaled = cv2.erode(scaled, np.ones((2, 2), np.uint8), iterations=1)
    if random.random() < 0.12:
        scaled = cv2.GaussianBlur(scaled, (3, 3), 0)

    bbox = get_char_bbox(scaled)
    if bbox is None:
        return canvas, None
    fx, fy, fw, fh = bbox

    crop = scaled[fy:fy+fh, fx:fx+fw]
    ch, cw = crop.shape

    px = x + fx
    py = y + fy
    # 禁止越界截断, 超界直接丢弃
    if px < 0 or py < 0 or px + cw > W or py + ch > H:
        return canvas, None

    roi = canvas[py:py+ch, px:px+cw]
    canvas[py:py+ch, px:px+cw] = np.maximum(roi, crop)
    return canvas, (px, py, px + cw, py + ch)


def synthesize_image(pool, canvas_w=640, canvas_h=256, n_chars=(2, 6),
                     scale_range=(0.9, 1.4), rot_range=(-5, 5), margin_x=30):
    canvas = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    n = random.randint(*n_chars)
    boxes = []

    cur_x = margin_x
    for _ in range(n):
        img, _ = pool.random_char()
        if img is None:
            continue

        scale = random.uniform(*scale_range)
        rotation = random.uniform(*rot_range)

        bbox_raw = get_char_bbox(img)
        if bbox_raw is None:
            continue
        est_w = int(bbox_raw[2] * scale) + random.randint(8, 30)

        if cur_x + est_w > canvas_w - margin_x:
            break

        est_h = int(bbox_raw[3] * scale)
        y_center = (canvas_h - est_h) // 2
        y_jitter = random.randint(-canvas_h // 8, canvas_h // 8)
        y_pos = y_center + y_jitter
        y_pos = max(0, min(y_pos, canvas_h - est_h - 1))

        canvas, bbox = place_char(canvas, img, cur_x, y_pos, scale, rotation)
        if bbox is not None:
            bx1, by1, bx2, by2 = bbox
            if bx2 - bx1 > 8 and by2 - by1 > 8:
                boxes.append(bbox)
                gap = random.randint(1, 6) if random.random() < 0.2 else random.randint(3, 28)
                cur_x = bx2 + gap

    # 整体加噪声
    if random.random() < 0.3:
        noise = np.random.normal(0, 3, canvas.shape).astype(np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return canvas, boxes


def boxes_to_yolo(boxes, img_w, img_h):
    lines = []
    for (x1, y1, x2, y2) in boxes:
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(1, min(x2, img_w))
        y2 = max(1, min(y2, img_h))
        w, h = x2 - x1, y2 - y1
        if w <= 1 or h <= 1:
            continue
        cx = (x1 + x2) / 2 / img_w
        cy = (y1 + y2) / 2 / img_h
        nw = w / img_w
        nh = h / img_h
        if 0 < cx < 1 and 0 < cy < 1 and 0 < nw <= 1 and 0 < nh <= 1:
            lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_dir', default='olhwdb_processed')
    parser.add_argument('--out_dir', default='yolo_hanzi_dataset')
    parser.add_argument('--train_count', type=int, default=40000)
    parser.add_argument('--val_count', type=int, default=4000)
    parser.add_argument('--canvas_w', type=int, default=640)
    parser.add_argument('--canvas_h', type=int, default=256)
    parser.add_argument('--min_chars', type=int, default=2)
    parser.add_argument('--max_chars', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    for subset, count in [('train', args.train_count), ('val', args.val_count)]:
        img_out = os.path.join(args.out_dir, 'images', subset)
        lbl_out = os.path.join(args.out_dir, 'labels', subset)
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        src_split = 'test' if subset == 'val' else 'train'
        if not os.path.exists(os.path.join(args.img_dir, src_split, 'shards.json')):
            src_split = 'train'

        random.seed(args.seed + (1 if subset == 'val' else 0))
        np.random.seed(args.seed + (1 if subset == 'val' else 0))

        print(f"[{subset}] source={src_split}, building pool...")
        pool = CharImagePool(args.img_dir, src_split)

        written, attempt = 0, 0
        pbar = tqdm(total=count, desc=f"Synthesize {subset}")
        while written < count:
            attempt += 1
            if attempt > count * 5:
                print(f"\nGave up after {attempt} attempts, got {written}")
                break
            canvas, boxes = synthesize_image(
                pool, canvas_w=args.canvas_w, canvas_h=args.canvas_h,
                n_chars=(args.min_chars, args.max_chars))
            if len(boxes) < args.min_chars:
                continue
            cv2.imwrite(os.path.join(img_out, f"{written:06d}.png"), canvas)
            with open(os.path.join(lbl_out, f"{written:06d}.txt"), 'w') as f:
                f.write('\n'.join(boxes_to_yolo(boxes, args.canvas_w, args.canvas_h)))
            written += 1
            pbar.update(1)
            pbar.set_postfix(boxes=len(boxes))
        pbar.close()

    yaml_path = os.path.join(args.out_dir, 'hanzi_detect.yaml')
    with open(yaml_path, 'w') as f:
        f.write(f"path: {os.path.abspath(args.out_dir)}\n")
        f.write("train: images/train\nval: images/val\nnc: 1\nnames:\n  0: hanzi\n")
    print(f"\nDone → {args.out_dir}/")


if __name__ == '__main__':
    main()
