"""
从 torchvision MNIST 测试集导出标准测试集 raw + bmp 到 TF 卡
用法: python gen_std_mnist.py <输出目录> [数量=15]
输出: <dir>/TEST/MNIST/std_<idx>_<label>.raw + .bmp
"""

import sys, os, struct
import numpy as np
from PIL import Image


def main(out_dir: str, count: int = 15):
    from torchvision import datasets

    ds = datasets.MNIST(root=os.path.join(os.path.dirname(__file__), "data"),
                        train=False, download=True)

    target = os.path.join(out_dir, "TEST", "MNIST")
    os.makedirs(target, exist_ok=True)

    # 确保每类至少 1 张, 总数不超过 count
    used = set()
    selected = []

    # 第一遍: 每类取 1 张
    for label in range(10):
        for i, (img, lbl) in enumerate(ds):
            if lbl == label and i not in used:
                selected.append((i, img, lbl))
                used.add(i)
                break

    # 第二遍: 补足到 count 张
    for i, (img, lbl) in enumerate(ds):
        if len(selected) >= count:
            break
        if i not in used:
            selected.append((i, img, lbl))
            used.add(i)

    print(f"Selected {len(selected)} images from MNIST test set")

    for idx, (orig_idx, img, label) in enumerate(selected):
        # MNIST PIL image is 28x28 grayscale, 0=black 255=white
        arr = np.array(img, dtype=np.uint8)

        # 验证 MNIST 是黑底白字 (大部分像素为 0)
        nonzero = (arr > 0).sum()
        print(f"  std_{idx:02d}_{label}.raw  shape={arr.shape}  nonzero={nonzero}/{784}")

        # raw: 28x28 uint8, 黑底白字 (与 MNIST 训练一致)
        raw_path = os.path.join(target, f"std_{idx:02d}_{label}.raw")
        with open(raw_path, "wb") as f:
            f.write(arr.tobytes())

        # bmp: 280x280 放大 10 倍, 展示用
        bmp = Image.fromarray(arr, mode="L").resize((280, 280), Image.NEAREST)
        bmp_path = os.path.join(target, f"std_{idx:02d}_{label}.bmp")
        bmp.save(bmp_path)

    print(f"Done. Files in {target}/")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python gen_std_mnist.py <SD卡盘符或输出路径> [数量]")
        print("Example: python gen_std_mnist.py D:/ 15")
        sys.exit(1)

    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    main(out, n)
