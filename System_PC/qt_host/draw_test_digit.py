"""
个人手写测试集采集工具 — 鼠标写字 → raw + bmp
用法: python draw_test_digit.py <输出目录>
输出: <dir>/TEST/USER/my_<idx>_<label>.raw + .bmp
"""

import sys, os
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QPushButton
)
from PySide6.QtCore import Qt, QPoint
from PySide6.QtGui import QPainter, QPen, QColor, QPixmap, QImage
from PIL import Image


CANVAS_W = 280
CANVAS_H = 280


class DrawWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(CANVAS_W, CANVAS_H)
        self.pixmap = QPixmap(CANVAS_W, CANVAS_H)
        self.pixmap.fill(Qt.black)  # 黑底
        self.last_pos = None
        self.setMouseTracking(True)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self.pixmap)
        painter.end()

    def mousePressEvent(self, event):
        self.last_pos = event.pos()

    def mouseMoveEvent(self, event):
        if self.last_pos is not None:
            painter = QPainter(self.pixmap)
            pen = QPen(Qt.white, 18, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            painter.setPen(pen)
            painter.drawLine(self.last_pos, event.pos())
            painter.end()
            self.last_pos = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        self.last_pos = None

    def clear(self):
        self.pixmap.fill(Qt.black)
        self.update()

    def get_image(self) -> np.ndarray:
        """返回 28x28 uint8 灰度图 (黑底白字, 与 MNIST 一致)"""
        img = self.pixmap.toImage().convertToFormat(QImage.Format_Grayscale8)
        ptr = img.bits()
        w, h = img.width(), img.height()
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(h, w).copy()

        # Bbox 裁剪
        coords = np.argwhere(arr > 20)
        if len(coords) == 0:
            return np.zeros((28, 28), dtype=np.uint8)

        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        crop = arr[y0:y1, x0:x1]

        # 等比缩放到 20x20
        h_c, w_c = crop.shape
        scale = 20.0 / max(h_c, w_c)
        new_h = max(1, int(h_c * scale))
        new_w = max(1, int(w_c * scale))
        pil_img = Image.fromarray(crop, mode="L")
        pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)

        # 居中贴到 28x28
        result = np.zeros((28, 28), dtype=np.uint8)
        y_off = (28 - new_h) // 2
        x_off = (28 - new_w) // 2
        resized = np.array(pil_img, dtype=np.uint8)
        result[y_off:y_off + new_h, x_off:x_off + new_w] = resized

        return result


class MainWindow(QWidget):
    def __init__(self, out_dir: str):
        super().__init__()
        self.out_dir = os.path.join(out_dir, "TEST", "USER")
        self.counter = 0
        self.setWindowTitle("个人手写测试集采集 (黑底白字)")

        layout = QVBoxLayout(self)

        self.draw_widget = DrawWidget()
        layout.addWidget(self.draw_widget, alignment=Qt.AlignCenter)

        # 标签选择
        label_layout = QHBoxLayout()
        label_layout.addWidget(QLabel("标签:"))
        self.cb_label = QComboBox()
        self.cb_label.addItems([str(i) for i in range(10)])
        label_layout.addWidget(self.cb_label)

        label_layout.addWidget(QLabel(f"  已保存: {self._count_existing()}"))
        layout.addLayout(label_layout)

        # 按钮
        btn_layout = QHBoxLayout()
        self.btn_save = QPushButton("保存 (S)")
        self.btn_save.clicked.connect(self._save)
        btn_layout.addWidget(self.btn_save)

        self.btn_clear = QPushButton("清除 (C)")
        self.btn_clear.clicked.connect(self._clear)
        btn_layout.addWidget(self.btn_clear)

        layout.addLayout(btn_layout)

        self.lb_status = QLabel("在黑底上写白字, 按保存")
        layout.addWidget(self.lb_status)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_S:
            self._save()
        elif event.key() == Qt.Key_C:
            self._clear()

    def _count_existing(self) -> int:
        os.makedirs(self.out_dir, exist_ok=True)
        return len([f for f in os.listdir(self.out_dir) if f.endswith('.raw')])

    def _save(self):
        arr = self.draw_widget.get_image()
        label = int(self.cb_label.currentText())

        os.makedirs(self.out_dir, exist_ok=True)
        raw_path = os.path.join(self.out_dir, f"my_{self.counter:02d}_{label}.raw")
        bmp_path = os.path.join(self.out_dir, f"my_{self.counter:02d}_{label}.bmp")

        with open(raw_path, "wb") as f:
            f.write(arr.tobytes())

        bmp = Image.fromarray(arr, mode="L").resize((280, 280), Image.NEAREST)
        bmp.save(bmp_path)

        self.counter += 1
        self.lb_status.setText(
            f"已保存: {raw_path}  label={label}  nonzero={(arr>0).sum()}/{784}"
        )
        self.draw_widget.clear()

    def _clear(self):
        self.draw_widget.clear()
        self.lb_status.setText("已清除, 黑底白字")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python draw_test_digit.py <SD卡盘符或输出路径>")
        print("Example: python draw_test_digit.py D:/")
        sys.exit(1)

    app = QApplication(sys.argv)
    win = MainWindow(sys.argv[1])
    win.show()
    sys.exit(app.exec())
