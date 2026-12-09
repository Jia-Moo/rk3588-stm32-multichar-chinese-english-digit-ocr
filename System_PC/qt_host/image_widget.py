"""
28×28 MNIST 图像预览 Widget
将 784 个 float 值渲染为灰度图像
"""

from PySide6.QtWidgets import QWidget
from PySide6.QtCore import Qt, QRect
from PySide6.QtGui import QPainter, QColor, QBrush, QPen


class ImageWidget(QWidget):
    """28×28 手写图像预览组件"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = [0.0] * 784      # 784 float values [0,1]
        self._pixel_size = 8          # 每个 MNIST 像素占多少屏幕像素
        self.setMinimumSize(28 * self._pixel_size + 4,
                           28 * self._pixel_size + 4)
        self.setMaximumSize(28 * self._pixel_size + 4,
                           28 * self._pixel_size + 4)

    def set_data(self, data: list):
        """设置 784 float 图像数据"""
        if len(data) == 784:
            self._data = list(data)
            self.update()

    def clear(self):
        """清除图像"""
        self._data = [0.0] * 784
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)

        ps = self._pixel_size
        margin = 2

        # 背景 (白色)
        painter.fillRect(self.rect(), QColor(255, 255, 255))

        # 绘制 28×28 像素
        for y in range(28):
            for x in range(28):
                val = self._data[y * 28 + x]
                # 将 [0,1] 映射为灰度 255(白)～0(黑)
                gray = int(255 * (1.0 - val))
                gray = max(0, min(255, gray))
                painter.fillRect(
                    margin + x * ps, margin + y * ps, ps, ps,
                    QColor(gray, gray, gray)
                )

        # 边框
        painter.setPen(QPen(QColor(100, 100, 100), 1))
        painter.drawRect(margin - 1, margin - 1,
                         28 * ps + 1, 28 * ps + 1)

        painter.end()
