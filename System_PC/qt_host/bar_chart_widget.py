"""
字符识别得分柱状图 — 支持 10 类 (MNIST) 或 62 类 (EMNIST)
EMNIST 模式下只显示 Top-10 以保持可读性
"""

from PySide6.QtWidgets import QWidget
from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter, QColor, QPen, QFont
from serial_worker import CHAR_MAP

BAR_COLORS = [
    QColor(31, 119, 180), QColor(255, 127, 14), QColor(44, 160, 44),
    QColor(214, 39, 40), QColor(148, 103, 189), QColor(140, 86, 75),
    QColor(227, 119, 194), QColor(127, 127, 127), QColor(188, 189, 34),
    QColor(23, 190, 207),
]

class BarChartWidget(QWidget):

    MAX_BARS = 10  # EMNIST: show top-10; MNIST: show all 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scores = []
        self._predicted = -1
        self.setMinimumSize(300, 180)

    def set_scores(self, scores: list, predicted: int = -1, labels: dict = None):
        self._scores = list(scores)
        self._predicted = predicted
        self._labels = labels or {}
        self.update()

    def clear(self):
        self._scores = []
        self._predicted = -1
        self._labels = {}
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        w = self.width()
        h = self.height()
        margin_left, margin_right = 40, 10
        margin_top, margin_bottom = 15, 25
        chart_w = w - margin_left - margin_right
        chart_h = h - margin_top - margin_bottom

        painter.fillRect(self.rect(), QColor(250, 250, 250))

        if not self._scores:
            painter.setPen(QColor(150, 150, 150))
            font = QFont("Microsoft YaHei", 11)
            painter.setFont(font)
            painter.drawText(margin_left, margin_top + chart_h // 2, "No data")
            painter.end()
            return

        n = len(self._scores)

        if n > self.MAX_BARS:
            # EMNIST: keep top-10
            indexed = sorted(enumerate(self._scores), key=lambda x: x[1], reverse=True)
            top_items = indexed[:self.MAX_BARS]
        else:
            top_items = list(enumerate(self._scores))

        num_bars = len(top_items)
        bar_w = max(8, chart_w / num_bars - 4)

        # Y axis reference lines
        painter.setPen(QPen(QColor(200, 200, 200), 1))
        for pct in [0, 25, 50, 75, 100]:
            y = int(margin_top + chart_h * (1.0 - pct / 100.0))
            painter.drawLine(margin_left, y, margin_left + chart_w, y)
            font = QFont("Microsoft YaHei", 7)
            painter.setFont(font)
            painter.setPen(QColor(120, 120, 120))
            painter.drawText(margin_left - 35, y + 4, f"{pct}%")

        # X axis labels (use _labels dict for Hanzi, CHAR_MAP for EMNIST, else str)
        painter.setPen(QColor(80, 80, 80))
        font = QFont("Microsoft YaHei", 9)
        painter.setFont(font)
        for i, (idx, _) in enumerate(top_items):
            x = int(margin_left + i * (chart_w / num_bars) + chart_w / (2 * num_bars))
            if hasattr(self, '_labels') and idx in self._labels:
                label = self._labels[idx]
            elif idx < len(CHAR_MAP):
                label = CHAR_MAP[idx]
            else:
                label = str(idx)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(label)
            painter.drawText(x - tw // 2, h - 5, label)

        # Bars
        for i, (idx, val) in enumerate(top_items):
            bar_x = int(margin_left + i * (chart_w / num_bars) + 2)
            bar_h = int(chart_h * val)
            bar_y = margin_top + chart_h - bar_h

            color = BAR_COLORS[i % len(BAR_COLORS)]
            if idx == self._predicted:
                color = color.darker(120)
            painter.setBrush(color)
            painter.setPen(Qt.NoPen)
            painter.drawRect(bar_x, bar_y, int(bar_w), bar_h)

            if val > 0.05:
                font = QFont("Microsoft YaHei", 7)
                painter.setFont(font)
                painter.setPen(QColor(40, 40, 40))
                text = f"{val*100:.1f}"
                fm = painter.fontMetrics()
                tw = fm.horizontalAdvance(text)
                painter.drawText(bar_x + int(bar_w) // 2 - tw // 2, bar_y - 2, text)

        # Border
        painter.setPen(QPen(QColor(150, 150, 150), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(margin_left, margin_top, chart_w, chart_h)

        painter.end()
