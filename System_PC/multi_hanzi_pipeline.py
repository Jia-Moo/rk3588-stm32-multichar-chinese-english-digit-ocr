"""
多字汉字识别管线: YOLO 检测字框 → 裁剪对齐 → Swin/ResNet 逐字识别 → 拼接结果
输入: STM32 轨迹点列表 [(x,y,pen_state), ...]
输出: 最终字符串 + 每字置信度
"""

import cv2
import numpy as np
import torch
import os, sys, json, time
from collections import namedtuple

# 导入单字模型和轨迹渲染
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'qt_host'))
from hanzi_model import HanziRecognizer, points_to_seq_features
from hanzi_render import render_strokes

CharResult = namedtuple('CharResult', ['char', 'conf', 'bbox'])


class MultiHanziPipeline:
    def __init__(self, yolo_path='model_data/yolo_hanzi.pt',
                 model_path='model_data/hanzi_swin.pth',
                 label_map_path='olhwdb_processed/label_map.json',
                 device='cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'

        # YOLO 检测器
        from ultralytics import YOLO
        self.yolo = YOLO(yolo_path)

        # 单字识别器
        self.recognizer = HanziRecognizer(model_path, label_map_path)
        if self.recognizer.model is None:
            raise RuntimeError(f"Failed to load model: {model_path}")

        # 标签映射
        with open(label_map_path, 'r', encoding='utf-8') as f:
            lm = json.load(f)
            self.id_to_char = {i: c for i, c in enumerate(lm['id_to_char'])}

    def render_full_image(self, points, canvas_w=640, canvas_h=256, thickness=3,
                           touch_w=316, touch_h=170, touch_x=2, touch_y=2):
        """
        将 STM32 触摸区坐标按比例映射到 YOLO 输入画布 (640×256)
        直接线性缩放, 不保持宽高比
        """
        import cv2
        img = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        r = max(1, thickness // 2)
        prev = None
        scale_x = canvas_w / touch_w
        scale_y = canvas_h / touch_h

        for x, y, pen in points:
            if pen == 0:
                prev = None
                continue
            nx = int((x - touch_x) * scale_x)
            ny = int((y - touch_y) * scale_y)
            nx = max(0, min(canvas_w - 1, nx))
            ny = max(0, min(canvas_h - 1, ny))
            if prev is not None:
                cv2.line(img, prev, (nx, ny), 255, thickness, cv2.LINE_AA)
            else:
                cv2.circle(img, (nx, ny), r, 255, -1, cv2.LINE_AA)
            prev = (nx, ny)

        return img

    def detect_boxes(self, img, conf_thres=0.3):
        """
        YOLO 检测汉字框
        Returns: [(x1,y1,x2,y2,conf), ...] 按 x 排序, 最多 6 个
        """
        # YOLO 需要 3 通道 RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        results = self.yolo(img_rgb, conf=conf_thres, verbose=False)

        boxes = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = box.conf[0].item()
                boxes.append((int(x1), int(y1), int(x2), int(y2), conf))

        # 按 x 中心排序
        boxes.sort(key=lambda b: (b[0] + b[2]) / 2)
        return boxes[:6]

    def crop_and_align(self, img, box, out_size=128, margin=0.15):
        """
        裁剪 bbox → 加 margin → 在裁剪图中找前景框 → 等比例缩放 → 居中贴到 128×128
        Returns: (128,128) uint8 对齐后的单字图
        """
        x1, y1, x2, y2 = box[:4]
        H, W = img.shape

        # 加 margin
        bw, bh = x2 - x1, y2 - y1
        pad = int(max(bw, bh) * margin)
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(W, x2 + pad)
        y2 = min(H, y2 + pad)

        crop = img[y1:y2, x1:x2]

        # 在裁剪图中找前景 bbox
        mask = (crop > 30).astype(np.uint8)
        coords = cv2.findNonZero(mask)
        if coords is None:
            # 退回直接 resize
            out = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
            return out

        fx, fy, fw, fh = cv2.boundingRect(coords)
        tight = crop[fy:fy+fh, fx:fx+fw]

        # 等比例缩放, 居中贴到 out_size
        th, tw = tight.shape
        scale = (out_size * 0.86) / max(th, tw)
        new_w = max(1, int(tw * scale))
        new_h = max(1, int(th * scale))
        scaled = cv2.resize(tight, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # 居中贴到黑底画布
        out = np.zeros((out_size, out_size), dtype=np.uint8)
        ox = (out_size - new_w) // 2
        oy = (out_size - new_h) // 2
        out[oy:oy+new_h, ox:ox+new_w] = scaled

        return out

    def recognize_char(self, img128):
        """
        单字识别 → (char, confidence)
        """
        tensor = torch.from_numpy(img128.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            logits = self.recognizer.model(tensor)
            probs = torch.softmax(logits, dim=1)

        top_prob, top_idx = torch.max(probs, dim=1)
        idx = top_idx.item()
        conf = top_prob.item()
        char = self.id_to_char.get(idx, f"U+{idx:04X}")
        return char, conf

    def recognize_multi(self, points, debug_dir=None):
        """
        完整多字识别管线
        Returns: (final_string, [(char, conf, bbox), ...])
        """
        t0 = time.time()

        # 1. 渲染全图
        img_full = self.render_full_image(points)
        if debug_dir:
            cv2.imwrite(os.path.join(debug_dir, 'full_render.png'), img_full)

        # 2. YOLO 检测
        boxes = self.detect_boxes(img_full)
        if not boxes:
            return "", []

        # 3. 逐字识别
        results = []
        img_boxes = cv2.cvtColor(img_full, cv2.COLOR_GRAY2RGB)
        for i, box in enumerate(boxes):
            aligned = self.crop_and_align(img_full, box)
            char, conf = self.recognize_char(aligned)

            results.append(CharResult(char, conf, box))

            if debug_dir:
                cv2.imwrite(os.path.join(debug_dir, f'char_{i:02d}_crop.png'),
                            img_full[box[1]:box[2], box[0]:box[2]])
                cv2.imwrite(os.path.join(debug_dir, f'char_{i:02d}_align128.png'), aligned)
                x1, y1, x2, y2 = box[:4]
                cv2.rectangle(img_boxes, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(img_boxes, str(i + 1), (x1 + 4, y1 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        if debug_dir:
            cv2.imwrite(os.path.join(debug_dir, 'yolo_boxes.png'), img_boxes)

        final_string = ''.join(r.char for r in results)
        elapsed = time.time() - t0
        print(f"[MultiHanzi] {len(results)} chars: '{final_string}' ({elapsed*1000:.0f}ms)")

        return final_string, results


# ==================== 测试入口 ====================

def main():
    print("Multi-Hanzi Pipeline Test")
    print("-" * 40)

    pipeline = MultiHanziPipeline(
        yolo_path='model_data/yolo_hanzi.pt',
        model_path='model_data/hanzi_swin.pth')

    # 模拟多字轨迹: "天地人" (写三个字)
    test_points = []
    # 字1 "孙" (左部)
    for i in range(80):
        test_points.append((50 + i, 160, 1))
    test_points.append((129, 160, 0))
    # 字2 "家" (中部)
    for i in range(70):
        test_points.append((200 + i, 140, 1))
    test_points.append((269, 140, 0))
    # 字3 "睦" (右部)
    for i in range(60):
        test_points.append((360 + i, 170, 1))
    test_points.append((419, 170, 0))

    os.makedirs('debug_multi', exist_ok=True)
    result_str, results = pipeline.recognize_multi(test_points, debug_dir='debug_multi')

    print(f"\nResult: '{result_str}'")
    for i, r in enumerate(results):
        print(f"  [{i}] {r.char} conf={r.conf:.3f} bbox={r.bbox}")
    print("\nDebug images saved to debug_multi/")


if __name__ == '__main__':
    main()
