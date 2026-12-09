"""
CASIA-HWDB 预处理 (流式版本 — 不爆内存)
Pass1: 扫描 .gnt → 构建 label map (只存字符集)
Pass2: 逐文件解析 → 逐张预处理 128×128 → 追加写入 .npy

用法:
  python prepare_casia.py --hwdb_dir CASIA_DATA/extracted
"""

import struct
import os
import sys
import json
import argparse
import numpy as np
from glob import glob
from tqdm import tqdm
from PIL import Image
from collections import defaultdict


def parse_gnt_header(data: bytes, offset: int):
    """解析一个样本的头部，不读取 bitmap"""
    sample_size = struct.unpack_from('<I', data, offset)[0]
    gb_code = data[offset + 4:offset + 6]
    width = struct.unpack_from('<H', data, offset + 6)[0]
    height = struct.unpack_from('<H', data, offset + 8)[0]
    bitmap_offset = offset + 10
    return sample_size, gb_code, width, height, bitmap_offset


def gb_to_unicode(gb_bytes: bytes):
    try:
        return gb_bytes.decode('gb2312')
    except:
        try:
            return gb_bytes.decode('gbk')
        except:
            return None


def preprocess_one(bitmap: bytes, width: int, height: int, target_size: int = 128):
    """单张 128×128 预处理"""
    img = np.frombuffer(bitmap, dtype=np.uint8).reshape(height, width).astype(np.float32)
    img = 255.0 - img
    img = np.clip(img, 0, 255)

    rows = np.any(img > 10, axis=1)
    cols = np.any(img > 10, axis=0)
    if not rows.any() or not cols.any():
        return np.zeros((target_size, target_size), dtype=np.uint8)

    y0, y1 = np.where(rows)[0][[0, -1]]
    x0, x1 = np.where(cols)[0][[0, -1]]
    crop = img[y0:y1 + 1, x0:x1 + 1]
    bw, bh = x1 - x0 + 1, y1 - y0 + 1

    inner = int(target_size * 0.86)
    if bw >= bh:
        sw, sh = inner, max(1, int(bh * inner / bw))
    else:
        sh, sw = inner, max(1, int(bw * inner / bh))

    pil = Image.fromarray(crop.astype(np.uint8))
    scaled = pil.resize((sw, sh), Image.BILINEAR)

    result = np.zeros((target_size, target_size), dtype=np.float32)
    ox, oy = (target_size - sw) // 2, (target_size - sh) // 2
    result[oy:oy + sh, ox:ox + sw] = np.array(scaled, dtype=np.uint8)

    return result  # uint8, 0-255, normalization done in Dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hwdb_dir', required=True)
    parser.add_argument('--out_dir', default='casia_processed')
    parser.add_argument('--size', type=int, default=128)
    parser.add_argument('--test_ratio', type=float, default=0.1)
    parser.add_argument('--delete_after', action='store_true',
                        help='Delete .gnt files after processing to save disk space')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    gnt_files = sorted(glob(os.path.join(args.hwdb_dir, '**', '*.gnt'), recursive=True))
    if not gnt_files:
        gnt_files = sorted(glob(os.path.join(args.hwdb_dir, '*.gnt')))

    if not gnt_files:
        print(f"ERROR: No .gnt files in {args.hwdb_dir}")
        sys.exit(1)

    print(f"Found {len(gnt_files)} .gnt files")

    # ========== Pass 1: 扫描构建 label map (只存字符, 不存 bitmap) ==========
    print("\nPass 1: building label map...")
    label_set = set()
    class_counts = defaultdict(int)

    for gnt_path in tqdm(gnt_files, desc="Scanning"):
        with open(gnt_path, 'rb') as f:
            data = f.read()

        offset = 0
        while offset + 10 <= len(data):
            sample_size, gb_code, width, height, bitmap_off = parse_gnt_header(data, offset)
            char = gb_to_unicode(gb_code)
            if char is not None:
                label_set.add(char)
                class_counts[char] += 1
            offset = bitmap_off + width * height
            if offset > len(data):
                break

    label_list = sorted(label_set)
    char_to_id = {c: i for i, c in enumerate(label_list)}

    print(f"  Classes: {len(label_list)}")
    print(f"  Total samples: {sum(class_counts.values()):,}")

    # Save label map
    with open(os.path.join(args.out_dir, 'label_map.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'char_to_id': char_to_id,
            'id_to_char': label_list
        }, f, ensure_ascii=False)

    # ========== Pass 2: 逐文件处理 ==========
    print("\nPass 2: preprocessing and saving...")

    # 随机种子确保可复现的 train/test 分割
    np.random.seed(42)

    # 按文件为单位分配 train/test (避免同文件内同字符泄露)
    n_files = len(gnt_files)
    file_indices = np.random.permutation(n_files)
    n_test_files = max(1, int(n_files * args.test_ratio))
    test_file_set = set(file_indices[:n_test_files])

    train_images = []
    train_labels = []
    test_images = []
    test_labels = []

    save_interval = 10000   # 每 1 万张 flush 一次 (内存友好)

    for fidx, gnt_path in enumerate(tqdm(gnt_files, desc="Processing")):
        is_test = fidx in test_file_set

        with open(gnt_path, 'rb') as f:
            data = f.read()

        offset = 0
        while offset + 10 <= len(data):
            sample_size, gb_code, width, height, bitmap_off = parse_gnt_header(data, offset)
            char = gb_to_unicode(gb_code)
            offset = bitmap_off + width * height
            if offset > len(data):
                break

            if char is None or char not in char_to_id:
                continue

            bitmap = data[bitmap_off:bitmap_off + width * height]
            proc = preprocess_one(bitmap, width, height, args.size)
            label_id = char_to_id[char]

            if is_test:
                test_images.append(proc)
                test_labels.append(label_id)
            else:
                train_images.append(proc)
                train_labels.append(label_id)

        # 节省磁盘: 处理完即删除 .gnt 文件
        if args.delete_after:
            try: os.remove(gnt_path)
            except: pass

        # Flush when buffer big enough
        if len(train_images) >= save_interval:
            _flush(args.out_dir, 'train', train_images, train_labels)
        if len(test_images) >= save_interval:
            _flush(args.out_dir, 'test', test_images, test_labels)

    # Final flush
    _flush(args.out_dir, 'train', train_images, train_labels, final=True)
    _flush(args.out_dir, 'test', test_images, test_labels, final=True)

    print(f"\nDone!")
    _print_stats(args.out_dir)


def _flush(out_dir, split, images, labels, final=False):
    if not images:
        return
    split_dir = os.path.join(out_dir, split)
    os.makedirs(split_dir, exist_ok=True)

    # 分片保存 — 不拼接,避免每次读整个文件
    existing = sorted(glob(os.path.join(split_dir, 'shard_*.npy')))
    shard_id = len(existing)

    img_path = os.path.join(split_dir, f'shard_{shard_id:04d}_img.npy')
    lbl_path = os.path.join(split_dir, f'shard_{shard_id:04d}_lbl.npy')

    np.save(img_path, np.stack(images, axis=0).astype(np.uint8))
    np.save(lbl_path, np.array(labels, dtype=np.int32))

    images.clear()
    labels.clear()


def _print_stats(out_dir):
    for split in ['train', 'test']:
        p = os.path.join(out_dir, split, 'images.npy')
        if os.path.exists(p):
            data = np.load(p, mmap_mode='r')
            print(f"  {split}: {data.shape[0]:,} images, {data.shape[1:]} "
                  f"({data.nbytes / 1024**3:.1f} GB)")


if __name__ == '__main__':
    main()
