#!/usr/bin/env python3
"""
手写数字识别 Qt6 上位机 — 入口程序
依赖: PySide6 >= 6.5
启动: python main.py
"""

import sys
import os

# 确保能找到同目录模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PySide6.QtWidgets import QApplication
from main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Handwritten Digit Recognition")
    app.setOrganizationName("HandwritingOCR")

    window = MainWindow()
    window.setWindowTitle("手写识别串口上位机")
    window.resize(950, 650)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
