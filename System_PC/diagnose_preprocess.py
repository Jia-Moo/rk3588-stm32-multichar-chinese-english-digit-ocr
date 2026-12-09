"""
诊断预处理管线: 模拟 STM32 的 canvas->28x28 流程, 对比 MNIST 特征
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from mnist_loader import load_mnist_flat
from train_fnn import softmax

# Load MNIST & FNN model
(_, _), (X_test, y_test) = load_mnist_flat()
X_mnist = X_test.reshape(-1, 28, 28)

data = np.load(os.path.join(os.path.dirname(__file__), 'model_data', 'fnn_weights.npz'))
W1, b1, W2, b2 = data['W1'], data['b1'], data['W2'], data['b2']

def fnn_predict(img28):
    flat = img28.flatten().reshape(1, -1)
    hidden = np.maximum(0, flat @ W1.T + b1)
    logits = hidden @ W2.T + b2
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return (exp_logits / exp_logits.sum(axis=1, keepdims=True)).flatten()

def simulate_canvas_digit(radius, shape_points):
    """Create binary canvas + preprocess like STM32"""
    canvas = np.zeros((140, 140), dtype=np.float32)

    for (x0, y0), (x1, y1) in shape_points:
        steps = max(abs(x1-x0), abs(y1-y0)) * 2 + 1
        for t in np.linspace(0, 1, steps):
            cx = int(x0 + t*(x1-x0))
            cy = int(y0 + t*(y1-y0))
            for dy in range(-radius, radius+1):
                for dx in range(-radius, radius+1):
                    if dx*dx + dy*dy <= radius*radius:
                        px, py = cx+dx, cy+dy
                        if 0 <= px < 140 and 0 <= py < 140:
                            canvas[py, px] = 255.0

    # Find bounding box
    rows = np.any(canvas > 0, axis=1)
    cols = np.any(canvas > 0, axis=0)
    if not rows.any():
        return None, None
    min_y, max_y = np.where(rows)[0][[0, -1]]
    min_x, max_x = np.where(cols)[0][[0, -1]]
    bw, bh = max_x - min_x + 1, max_y - min_y + 1

    # Scale to 20x20 maintaining aspect ratio
    if bw >= bh:
        sw, sh = 20, max(1, int(bh * 20 / bw))
    else:
        sh, sw = 20, max(1, int(bw * 20 / bh))
    sf = bw / sw

    img20 = np.zeros((sh, sw), dtype=np.float32)
    for y in range(sh):
        for x in range(sw):
            sfx = min_x + x * sf
            sfy = min_y + y * sf
            x0, y0 = int(sfx), int(sfy)
            x1, y1 = min(x0+1, 139), min(y0+1, 139)
            fx, fy = sfx - x0, sfy - y0
            q11, q21 = canvas[y0, x0], canvas[y1, x0]
            q12, q22 = canvas[y0, x1], canvas[y1, x1]
            img20[y, x] = q11*(1-fx)*(1-fy) + q21*(1-fx)*fy + q12*fx*(1-fy) + q22*fx*fy

    # Center in 28x28
    ox, oy = (28 - sw) // 2, (28 - sh) // 2
    img28 = np.zeros((28, 28), dtype=np.float32)
    img28[oy:oy+sh, ox:ox+sw] = img20
    img28 /= 255.0

    return img28, canvas

# Draw a "3" shape
shape_3 = [
    ((50,25),(90,25)),   # top bar
    ((90,25),(60,50)),   # right curve top
    ((60,50),(90,75)),   # middle right
    ((90,75),(50,95)),   # bottom curve
    ((50,95),(85,95)),   # bottom bar
]

print("=" * 65)
print("STM32 Pipeline Simulation: Stroke Radius vs Recognition")
print("=" * 65)
for radius in [2, 3, 4, 5, 6]:
    img28, _ = simulate_canvas_digit(radius, shape_3)
    if img28 is None:
        continue
    probs = fnn_predict(img28)
    pred = np.argmax(probs)
    conf = probs[pred]
    nz = np.sum(img28 > 0.01)
    mean_nz = np.mean(img28[img28 > 0.01]) if nz > 0 else 0
    top3_idx = np.argsort(probs)[::-1][:3]
    top3_str = " ".join(f"{i}:{probs[i]*100:.0f}%" for i in top3_idx)
    print(f"  radius={radius}: pred={pred} conf={conf*100:.1f}%  "
          f"nz={nz:3d}/784 mean={mean_nz:.3f}  top3=[{top3_str}]")

print()
print("=" * 65)
print("MNIST Reference: Real '3' samples")
print("=" * 65)
count = 0
for idx in np.where(y_test == 3)[0]:
    s = X_mnist[idx]
    probs = fnn_predict(s)
    pred = np.argmax(probs)
    conf = probs[pred]
    nz = np.sum(s > 0.01)
    mean_nz = np.mean(s[s > 0.01]) if nz > 0 else 0
    top3_idx = np.argsort(probs)[::-1][:3]
    top3_str = " ".join(f"{i}:{probs[i]*100:.0f}%" for i in top3_idx)
    print(f"  MNIST {count}: pred={pred} conf={conf*100:.1f}%  "
          f"nz={nz:3d}/784 mean={mean_nz:.3f}  top3=[{top3_str}]")
    count += 1
    if count >= 5:
        break

print()
print("=" * 65)
print("MNIST Distribution Stats (all digits)")
print("=" * 65)
for d in range(10):
    mask = y_test == d
    nz_vals = [np.sum(X_mnist[i] > 0.01) for i in np.where(mask)[0]]
    mean_vals = [np.mean(X_mnist[i][X_mnist[i] > 0.01]) for i in np.where(mask)[0]]
    print(f"  digit {d}: nz_pixels={np.mean(nz_vals):.0f}~{np.max(nz_vals):.0f}  "
          f"intensity={np.mean(mean_vals):.3f}")

print()
print("=" * 65)
print("Key Differences")
print("=" * 65)
print("  MNIST: grayscale with anti-aliased edges, intensity 0.3-0.7 mean")
print("  STM32: binary canvas, sharp edges, intensity ~1.0 core, ~0.5 edge")
print("  FIX 1: Increase BRUSH_RADIUS (2 -> 4) to match MNIST stroke width")
print("  FIX 2: Add 3x3 box blur to 28x28 output to soften edges")
print("  FIX 3: Normalize so max pixel = 1.0 (already done)")
