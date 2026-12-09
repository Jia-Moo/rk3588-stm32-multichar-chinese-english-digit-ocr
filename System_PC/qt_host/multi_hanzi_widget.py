"""
多字汉字识别弹窗: 显示 YOLO 检测框 + 逐字对齐图 + 识别结果
"""

import os, time
import numpy as np
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QGroupBox, QScrollArea
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QFont

from multi_hanzi_pipeline import MultiHanziPipeline


def _char_to_gb_hex(ch):
    try:
        return ch.encode("gb2312").hex().upper()
    except (UnicodeEncodeError, LookupError):
        return "A1F5"


class MultiHanziWidget(QWidget):
    """多字汉字识别弹窗"""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("多字汉字识别")
        self.setMinimumSize(800, 600)

        self.pipeline = None
        self.debug_dir = None

        self._init_ui()
        self._init_pipeline()

    def _init_pipeline(self):
        base = os.path.join(os.path.dirname(__file__), '..', 'model_data')
        yolo_pt = os.path.join(base, 'yolo_hanzi.pt')
        swin_pt = os.path.join(base, 'hanzi_swin.pth')
        lbl_pt = os.path.join(os.path.dirname(__file__), '..', 'olhwdb_processed', 'label_map.json')
        if os.path.exists(yolo_pt) and os.path.exists(swin_pt):
            try:
                self.pipeline = MultiHanziPipeline(yolo_pt, swin_pt, label_map_path=lbl_pt)
                self.debug_dir = os.path.join(os.path.dirname(__file__), '..', 'debug_multi')
                print("[MultiWidget] Pipeline ready")
            except Exception as e:
                self.lb_status.setText(f"模型加载失败: {e}")
                print(f"[MultiWidget] Pipeline init failed: {e}")
        else:
            self.lb_status.setText("模型文件缺失")

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # 状态栏
        self.lb_status = QLabel("就绪")
        self.lb_status.setFont(QFont("Microsoft YaHei", 10))
        layout.addWidget(self.lb_status)

        # 图像区: YOLO 检测图 + 逐字对齐图
        img_group = QGroupBox("检测 & 对齐")
        img_layout = QVBoxLayout(img_group)

        # YOLO 框叠加图
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("YOLO 检测:"))
        self.lb_yolo = QLabel()
        self.lb_yolo.setMinimumSize(640, 260)
        self.lb_yolo.setStyleSheet("background-color: black;")
        self.lb_yolo.setAlignment(Qt.AlignCenter)
        row1.addWidget(self.lb_yolo)
        img_layout.addLayout(row1)

        # 逐字对齐图 (水平排)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("逐字对齐:"))
        self.char_labels = []
        chars_layout = QHBoxLayout()
        for i in range(6):
            lb = QLabel()
            lb.setFixedSize(132, 132)
            lb.setStyleSheet("background-color: black;")
            lb.setAlignment(Qt.AlignCenter)
            chars_layout.addWidget(lb)
            self.char_labels.append(lb)
        row2.addLayout(chars_layout)
        img_layout.addLayout(row2)

        layout.addWidget(img_group)

        # 结果区
        result_group = QGroupBox("识别结果")
        result_layout = QVBoxLayout(result_group)
        self.lb_result = QLabel("--")
        self.lb_result.setFont(QFont("Microsoft YaHei", 24, QFont.Bold))
        self.lb_result.setStyleSheet("color: #D32F2F;")
        self.lb_result.setAlignment(Qt.AlignCenter)
        result_layout.addWidget(self.lb_result)

        self.lb_details = QLabel("")
        self.lb_details.setFont(QFont("Microsoft YaHei", 11))
        self.lb_details.setAlignment(Qt.AlignCenter)
        result_layout.addWidget(self.lb_details)

        layout.addWidget(result_group)

        # 按钮
        btn_layout = QHBoxLayout()
        self.btn_recognize = QPushButton("识别 (RECOGNIZE)")
        self.btn_recognize.setMinimumHeight(40)
        self.btn_recognize.clicked.connect(self._do_recognize)
        btn_layout.addWidget(self.btn_recognize)
        layout.addLayout(btn_layout)

    def _qimg_from_npy(self, img_array):
        """numpy (H,W) or (H,W,3) uint8 → QPixmap"""
        if img_array.ndim == 3:
            img_array = img_array[:, :, 0]  # 取单通道
        h, w = img_array.shape
        img_disp = 255 - img_array
        img_disp = np.ascontiguousarray(img_disp)
        qimg = QImage(img_disp.data, w, h, w, QImage.Format_Grayscale8)
        return QPixmap.fromImage(qimg)

    def recognize(self, points):
        """执行多字识别并更新 UI"""
        if self.pipeline is None:
            self.lb_status.setText("模型未加载")
            return "", []

        os.makedirs(self.debug_dir, exist_ok=True) if self.debug_dir else None
        self.lb_status.setText("识别中...")

        final_str, results = self.pipeline.recognize_multi(points, debug_dir=self.debug_dir)

        if not results:
            self.lb_status.setText("未检测到汉字")
            self.lb_result.setText("?")
            self.lb_details.setText("")
            return "", []

        # 先清空所有字符位
        for lb in self.char_labels:
            lb.clear()
        self.lb_yolo.clear()

        # 显示 YOLO 检测图 (彩色, 不反色)
        yolo_img_path = os.path.join(self.debug_dir, 'yolo_boxes.png') if self.debug_dir else None
        if yolo_img_path and os.path.exists(yolo_img_path):
            import cv2
            img = cv2.imread(yolo_img_path)
            if img is not None:
                h, w, ch = img.shape
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                qimg = QImage(img_rgb.data, w, h, ch * w, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(qimg)
                pixmap = pixmap.scaled(640, 260, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.lb_yolo.setPixmap(pixmap)

        # 显示逐字对齐图 (先全部清空, 再加载当前结果)
        for lb in self.char_labels:
            lb.clear()
        for i in range(min(6, len(results))):
            path = os.path.join(self.debug_dir, f'char_{i:02d}_align128.png') if self.debug_dir else None
            if path and os.path.exists(path):
                import cv2
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    pixmap = self._qimg_from_npy(img)
                    pixmap = pixmap.scaled(128, 128, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                    self.char_labels[i].setPixmap(pixmap)

        # 显示结果 + 触屏位置映射
        self.lb_result.setText(final_str[:12])
        detail_lines = []
        # YOLO 画布 → STM32 触屏区 线性映射
        sx = 316 / 640  # touch_w / yolo_w
        sy = 170 / 256  # touch_h / yolo_h
        for i, r in enumerate(results[:6]):
            x1, y1, x2, y2 = r.bbox[:4]
            tx = int(x1 * sx) + 2
            ty = int(y1 * sy) + 2
            tw = int((x2 - x1) * sx)
            th = int((y2 - y1) * sy)
            detail_lines.append(
                f"{i+1}. {r.char} {r.conf*100:.1f}%  "
                f"pos=({tx},{ty}) size={tw}×{th}")
        self.lb_details.setText("\n".join(detail_lines))
        self.lb_status.setText(f"完成: {len(results)} 字")

        return final_str, results

    def _do_recognize(self):
        """手动触发识别 (由外部调用, 这里做占位)"""
        self.lb_status.setText("请通过串口采集轨迹后点击识别")


# 全局单例
_multi_hanzi_win = None


def get_multi_hanzi_window():
    global _multi_hanzi_win
    if _multi_hanzi_win is None:
        _multi_hanzi_win = MultiHanziWidget()
    return _multi_hanzi_win
