"""
OLHWDB 在线轨迹预处理 — 用 hanzi_render 渲染成 128x128 图像
输出格式与 HWDB 的 casia_processed/ 完全兼容

.pot 常见格式:
  uint16 LE sample_size
  uint16 BE tag_quwei (区位码, 各字节 +0xA1 = GB2312)
  uint16 BE reserved
  uint16 LE n_strokes
  每笔: (int16 LE x, int16 LE y) ... 直到 (-1,0) 一笔结束
  (-1, -1) 一个字符结束
"""

import struct, os, sys, json, argparse, glob
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'qt_host'))
from hanzi_render import render_strokes


def parse_pot_file(filepath):
    """按 n_strokes + (-1,0)/(-1,-1) 分笔标记读点"""
    samples = []
    with open(filepath, 'rb') as f:
        data = f.read()
    offset, L = 0, len(data)
    while offset + 8 <= L:
        start = offset
        sample_size = struct.unpack_from('<H', data, offset)[0]
        if sample_size < 8 or start + sample_size > L: break
        tag_be = struct.unpack_from('>H', data, offset + 2)[0]
        n_strokes = struct.unpack_from('<H', data, offset + 6)[0]
        # tag 是区位码 (quwei): 高字节=区, 低字节=位
        # 区=0 → ASCII (chr(位)); 区>=1 → GB2312(区+0xA0, 位+0xA0)
        tag_le = struct.unpack_from('<H', data, offset + 2)[0]
        n_strokes = struct.unpack_from('<H', data, offset + 6)[0]
        # LE: 低位=0→ASCII(高位); 低位≠0→GBK(tag_le直接就是GB码)
        if (tag_le & 0xFF) == 0:
            gb_code = bytes([(tag_le >> 8) & 0xFF])
        else:
            gb_code = struct.pack('>H', tag_le)

        pos = offset + 8
        pts = []
        char_end = False
        for _ in range(n_strokes):
            if char_end: break
            while pos + 4 <= start + sample_size:
                x, y = struct.unpack_from('<hh', data, pos); pos += 4
                pts.append((x, y))
                if x == -1 and y == 0: break
                if x == -1 and y == -1: char_end = True; break

        if not char_end and pos + 4 <= start + sample_size:
            x, y = struct.unpack_from('<hh', data, pos)
            if x == -1 and y == -1:
                pts.append((x, y)); pos += 4

        if pts:
            samples.append((gb_code, pts))
        offset = start + sample_size
    return samples


def gb_to_unicode(gb_bytes):
    try: return gb_bytes.decode('gbk')
    except:
        try: return gb_bytes.decode('gb2312')
        except: return None


def points_to_traj(pts):
    """平面点列表 → (x,y,pen_state), 兼容 (-1,0)/(-1,-1) 分笔标记"""
    if not pts: return []
    strokes, cur = [], []
    for x, y in pts:
        if x == -1 and y == 0:          # 一笔结束
            if cur: strokes.append(cur); cur = []
        elif x == -1 and y == -1:       # 一字结束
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


def flush(imgs, lbls, split, sid, out_dir, force=False, shard_size=10000):
    if not imgs: return sid
    if not force and len(imgs) < shard_size: return sid
    d = os.path.join(out_dir, split)
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, f'shard_{sid:04d}_img.npy'),
            np.stack(imgs, axis=0).astype(np.uint8))
    np.save(os.path.join(d, f'shard_{sid:04d}_lbl.npy'),
            np.array(lbls, dtype=np.int32))
    imgs.clear(); lbls.clear()
    return sid + 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pot_dir', default='OLHWDB_DATA/extracted')
    parser.add_argument('--out_dir', default='olhwdb_processed')
    parser.add_argument('--test_ratio', type=float, default=0.1)
    parser.add_argument('--delete_after', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    pot_files = sorted(glob.glob(os.path.join(args.pot_dir, '**', '*.pot'), recursive=True))
    if not pot_files:
        pot_files = sorted(glob.glob(os.path.join(args.pot_dir, '*.pot')))
    print(f"Found {len(pot_files)} .pot files")

    # Pass 1
    print("\nPass 1: building label map...")
    label_set, total = set(), 0
    for fp in tqdm(pot_files, desc="Scanning"):
        for gb_code, pts_list in parse_pot_file(fp):
            ch = gb_to_unicode(gb_code)
            if ch: label_set.add(ch); total += 1
    label_list = sorted(label_set)
    char_to_id = {c: i for i, c in enumerate(label_list)}
    print(f"  Classes: {len(label_list)}  Samples: {total:,}")
    with open(os.path.join(args.out_dir, 'label_map.json'), 'w', encoding='utf-8') as f:
        json.dump({'char_to_id': char_to_id, 'id_to_char': label_list}, f, ensure_ascii=False)

    # Pass 2
    print("\nPass 2: rendering and saving...")
    np.random.seed(42)
    n_test_files = max(1, int(len(pot_files) * args.test_ratio))
    test_set = set(np.random.permutation(len(pot_files))[:n_test_files])

    train_imgs, train_lbls = [], []
    test_imgs,  test_lbls  = [], []
    train_sid, test_sid = 0, 0

    for fidx, fp in enumerate(tqdm(pot_files, desc="Processing")):
        is_test = fidx in test_set
        for gb_code, pts_list in parse_pot_file(fp):
            ch = gb_to_unicode(gb_code)
            if ch is None or ch not in char_to_id: continue
            traj = points_to_traj(pts_list)
            if not traj: continue
            img = render_strokes(
                traj, canvas_size=128, thickness=3, draw_stroke_endpoints=True,
            )
            if img.max() == 0: continue
            if is_test:
                test_imgs.append(img); test_lbls.append(char_to_id[ch])
            else:
                train_imgs.append(img); train_lbls.append(char_to_id[ch])

        if args.delete_after:
            try: os.remove(fp)
            except: pass

        train_sid = flush(train_imgs, train_lbls, 'train', train_sid, args.out_dir)
        test_sid  = flush(test_imgs,  test_lbls,  'test',  test_sid,  args.out_dir)

    train_sid = flush(train_imgs, train_lbls, 'train', train_sid, args.out_dir, force=True)
    test_sid  = flush(test_imgs,  test_lbls,  'test',  test_sid,  args.out_dir, force=True)

    for split in ['train', 'test']:
        sd = os.path.join(args.out_dir, split)
        os.makedirs(sd, exist_ok=True)
        shards = sorted(glob.glob(os.path.join(sd, 'shard_*_img.npy')))
        info, total = [], 0
        for s in shards:
            n = np.load(s, mmap_mode='r').shape[0]
            info.append({'path': s, 'size': n}); total += n
        with open(os.path.join(sd, 'shards.json'), 'w') as f:
            json.dump({'shards': info, 'total': total}, f)
        print(f"  {split}: {len(info)} shards, {total:,} images")

    print(f"\nDone. Train with: python train_casia.py --data_dir {args.out_dir} --no_resume")


if __name__ == '__main__':
    main()
