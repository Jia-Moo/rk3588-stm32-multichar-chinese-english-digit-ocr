"""
OLHWDB 序列轨迹预处理 — 保留原始点序列和笔画分界
输出: olhwdb_seq_768/ — 对齐 olhwdb_processed 样本顺序

每样本:
  xy: uint16 [768, 2], 坐标 scale=256, padding=0
  flags: uint8 [768], bit0=pen_down, bit1=stroke_start, bit2=stroke_end
  length: uint16, 有效点数
  label: int32, 类别ID
  index: int64, 全局样本序号 (用于对齐检查)

Shard: 4096个样本/shard, .npz格式, ~15GB total
"""

import struct, os, sys, json, argparse, glob
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'qt_host'))
from hanzi_render import render_strokes


def parse_pot_file(filepath):
    """同 prepare_olhwdb.py: 按 n_strokes + (-1,0)/(-1,-1) 读点"""
    samples = []
    with open(filepath, 'rb') as f:
        data = f.read()
    offset, L = 0, len(data)
    while offset + 8 <= L:
        start = offset
        sample_size = struct.unpack_from('<H', data, offset)[0]
        if sample_size < 8 or start + sample_size > L: break
        tag_le = struct.unpack_from('<H', data, offset + 2)[0]
        n_strokes = struct.unpack_from('<H', data, offset + 6)[0]

        # tag → GBK
        if (tag_le & 0xFF) == 0:
            gb_code = bytes([(tag_le >> 8) & 0xFF])
        else:
            gb_code = struct.pack('>H', tag_le)

        pos = offset + 8
        pts = []; char_end = False
        for _ in range(n_strokes):
            if char_end: break
            while pos + 4 <= start + sample_size:
                x, y = struct.unpack_from('<hh', data, pos); pos += 4
                pts.append((x, y))
                if x == -1 and y == 0: break
                if x == -1 and y == -1: char_end = True; break
        if not char_end and pos + 4 <= start + sample_size:
            x, y = struct.unpack_from('<hh', data, pos)
            if x == -1 and y == -1: pts.append((x, y))

        if pts: samples.append((gb_code, pts))
        offset = start + sample_size
    return samples


def gb_to_unicode(gb_bytes):
    try: return gb_bytes.decode('gbk')
    except:
        try: return gb_bytes.decode('gb2312')
        except: return None


def points_to_traj(pts):
    """平面点列表 → (x,y,pen_state), 兼容 (-1,0)/(-1,-1) 分笔标记 (同 prepare_olhwdb.py)"""
    if not pts: return []
    strokes, cur = [], []
    for x, y in pts:
        if x == -1 and y == 0:
            if cur: strokes.append(cur); cur = []
        elif x == -1 and y == -1:
            if cur: strokes.append(cur); cur = []
            break
        else:
            cur.append((x, y))
    if cur: strokes.append(cur)
    traj = []
    for s in strokes:
        for i, (x, y) in enumerate(s):
            traj.append((x, y, 0 if i == len(s) - 1 else 1))
    return traj


def extract_strokes(pts):
    """原始点列表 → 按 (-1,0)/(-1,-1) 分割笔画"""
    strokes, cur = [], []
    for x, y in pts:
        if x == -1 and y == 0:
            if cur: strokes.append(cur); cur = []
        elif x == -1 and y == -1:
            if cur: strokes.append(cur); cur = []
            break
        else:
            cur.append((x, y))
    if cur: strokes.append(cur)
    return strokes


def resample_to_len(seq, target_len):
    """按路径长度均匀重采样到 target_len"""
    if len(seq) <= target_len:
        return seq
    # 计算累计路径长度
    dx = np.diff(np.array(seq)[:, 0]).astype(float)
    dy = np.diff(np.array(seq)[:, 1]).astype(float)
    seg_len = np.sqrt(dx*dx + dy*dy)
    cumlen = np.concatenate([[0], np.cumsum(seg_len)])
    total = cumlen[-1]
    if total == 0: return seq[:target_len]
    sample_pos = np.linspace(0, total, target_len)
    indices = np.clip(np.searchsorted(cumlen, sample_pos, side='right') - 1, 0, len(seq)-1)
    return [seq[i] for i in indices.tolist()]


def resample_strokes_global(strokes, max_len):
    """超过max_len时按每笔路径长度全局分配采样点, 每笔至少1点"""
    total_pts = sum(len(s) for s in strokes)
    if total_pts <= max_len:
        return strokes

    def _path_len(stroke):
        if len(stroke) < 2: return 1.0
        a = np.asarray(stroke, dtype=np.float32)
        d = np.diff(a, axis=0)
        return float(np.sqrt((d*d).sum(axis=1)).sum()) + 1e-6

    lens = np.array([_path_len(s) for s in strokes], dtype=np.float64)
    w = lens / lens.sum()
    alloc = np.ones(len(strokes), dtype=np.int32)
    remain = max_len - len(strokes)
    if remain > 0:
        extra = np.floor(w * remain).astype(np.int32)
        alloc += extra
        while alloc.sum() < max_len:
            i = np.argmax(w - extra / max(1, remain))
            alloc[i] += 1; extra[i] += 1

    new_strokes = []
    for s, n in zip(strokes, alloc):
        new_strokes.append(resample_to_len(s, max(1, int(n))))
    return new_strokes


def process_sample(pts, max_len=768, canvas=128):
    """笔画分割→坐标归一化→全局重采样→uint16编码"""
    strokes = extract_strokes(pts)
    if not strokes: return None

    # 全局bbox
    all_pts = [p for s in strokes for p in s]
    xs, ys = [p[0] for p in all_pts], [p[1] for p in all_pts]
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    bw, bh = max(1, xmax-xmin), max(1, ymax-ymin)
    tg = int(canvas * 0.86); sc = tg / max(bw, bh)
    ox = int((canvas - bw * sc) / 2); oy = int((canvas - bh * sc) / 2)
    sf = sc * 256.0  # scale for uint16

    # 全局重采样
    strokes = resample_strokes_global(strokes, max_len)

    xy_out = np.zeros((max_len, 2), dtype=np.uint16)
    flags_out = np.zeros(max_len, dtype=np.uint8)
    pos = 0

    for stroke in strokes:
        norm = [(int((p[0]-xmin)*sf + ox*256), int((p[1]-ymin)*sf + oy*256)) for p in stroke]
        for pi, (qx, qy) in enumerate(norm):
            if pos >= max_len: break
            xy_out[pos,0] = min(qx, 65535); xy_out[pos,1] = min(qy, 65535)
            flag = 1
            if pi == 0: flag |= 2
            if pi == len(norm)-1: flag |= 4
            flags_out[pos] = flag
            pos += 1

    if pos == 0: return None
    return xy_out, flags_out, pos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pot_dir', default='OLHWDB_DATA/extracted')
    parser.add_argument('--out_dir', default='olhwdb_seq_768')
    parser.add_argument('--max_len', type=int, default=768)
    parser.add_argument('--shard_size', type=int, default=4096)
    parser.add_argument('--test_ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_files', type=int, default=0, help='只跑前N个pot文件(debug用)')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    pot_files = sorted(glob.glob(os.path.join(args.pot_dir, '**', '*.pot'), recursive=True))
    if not pot_files:
        pot_files = sorted(glob.glob(os.path.join(args.pot_dir, '*.pot')))
    if args.max_files > 0:
        pot_files = pot_files[:args.max_files]
    print(f"Found {len(pot_files)} .pot files")

    # 加载 image label_map (对齐用)
    img_label_map_path = os.path.join('olhwdb_processed', 'label_map.json')
    if not os.path.exists(img_label_map_path):
        print(f"ERROR: {img_label_map_path} not found. Run prepare_olhwdb.py first.")
        sys.exit(1)
    with open(img_label_map_path, 'r', encoding='utf-8') as f:
        img_label_map = json.load(f)
    char_to_id = img_label_map['char_to_id']
    print(f"Image label_map: {len(char_to_id)} classes")

    # Pass 1: 统计对齐样本数
    print("\nPass 1: counting aligned samples...")
    aligned_count = 0
    for fp in tqdm(pot_files, desc="Scan"):
        for gb_code, pts in parse_pot_file(fp):
            ch = gb_to_unicode(gb_code)
            if ch and ch in char_to_id:
                aligned_count += 1
    print(f"  Total aligned samples: {aligned_count:,}")

    # train/test split (same seed & method as prepare_olhwdb.py)
    np.random.seed(args.seed)
    n_files = len(pot_files)
    file_idx = np.random.permutation(n_files)
    n_test_files = max(1, int(n_files * args.test_ratio))
    test_file_set = set(file_idx[:n_test_files])

    print(f"\nPass 2: processing sequences (max_len={args.max_len})...")

    def _flush(buf, split, sid, force=False):
        if not buf['xy']: return sid
        if (not force) and len(buf['xy']) < args.shard_size: return sid
        d = os.path.join(args.out_dir, split)
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(
            os.path.join(d, f'seq_{split}_{sid:05d}.npz'),
            xy=np.stack(buf['xy'], axis=0).astype(np.uint16),
            flags=np.stack(buf['flags'], axis=0).astype(np.uint8),
            lengths=np.array(buf['lengths'], dtype=np.uint16),
            labels=np.array(buf['labels'], dtype=np.int32),
            indices=np.array(buf['indices'], dtype=np.int64),
            file_ids=np.array(buf['file_ids'], dtype=np.int16),
            sample_ids=np.array(buf['sample_ids'], dtype=np.int32),
        )
        for k in buf: buf[k].clear()
        return sid + 1

    train_buf = {'xy':[],'flags':[],'lengths':[],'labels':[],'indices':[],'file_ids':[],'sample_ids':[]}
    test_buf = {'xy':[],'flags':[],'lengths':[],'labels':[],'indices':[],'file_ids':[],'sample_ids':[]}
    global_idx, train_count, test_count = 0, 0, 0
    train_sid, test_sid = 0, 0

    for fidx, fp in enumerate(tqdm(pot_files, desc="Process")):
        is_test = fidx in test_file_set
        for raw_sid, (gb_code, pts) in enumerate(parse_pot_file(fp)):
            ch = gb_to_unicode(gb_code)
            if ch is None or ch not in char_to_id: continue
            # 空图过滤 (与 prepare_olhwdb.py 保持一致, 确保样本对齐)
            traj = points_to_traj(pts)
            if not traj: continue
            img = render_strokes(
                traj, canvas_size=128, thickness=3, draw_stroke_endpoints=True,
            )
            if img.max() == 0: continue
            result = process_sample(pts, max_len=args.max_len)
            if result is None: continue
            xy, flags, n = result

            buf = test_buf if is_test else train_buf
            buf['xy'].append(xy); buf['flags'].append(flags)
            buf['lengths'].append(n)
            buf['labels'].append(char_to_id[ch])
            buf['indices'].append(global_idx)
            buf['file_ids'].append(fidx); buf['sample_ids'].append(raw_sid)
            global_idx += 1
            if is_test: test_count += 1
            else: train_count += 1

        train_sid = _flush(train_buf, 'train', train_sid)
        test_sid = _flush(test_buf, 'test', test_sid)

    train_sid = _flush(train_buf, 'train', train_sid, force=True)
    test_sid = _flush(test_buf, 'test', test_sid, force=True)

    # Meta
    meta = {
        'max_len': args.max_len, 'coord_scale': 256, 'image_size': 128,
        'shard_size': args.shard_size, 'feature_dim_runtime': 8,
        'aligned_to': 'olhwdb_processed',
        'features': ['x_norm','y_norm','dx','dy','pen_down','stroke_start','stroke_end','progress'],
        'total_samples': global_idx, 'train_count': train_count, 'test_count': test_count,
        'train_shards': train_sid, 'test_shards': test_sid,
        'seed': args.seed, 'test_ratio': args.test_ratio,
    }
    with open(os.path.join(args.out_dir, 'seq_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    # 复用图像 label_map
    with open(os.path.join(args.out_dir, 'label_map.json'), 'w', encoding='utf-8') as f:
        json.dump(img_label_map, f, ensure_ascii=False)

    print(f"\nDone. {global_idx:,} total samples")
    print(f"  Train: {train_count:,} samples, {train_sid} shards")
    print(f"  Test:  {test_count:,} samples, {test_sid} shards")


if __name__ == '__main__':
    main()
