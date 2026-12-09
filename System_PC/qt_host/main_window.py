"""
Qt6 主窗口 — 手写数字识别上位机
整合: 串口控制、28x28图像预览、识别结果、置信度排行、
      0~9得分柱状图、历史记录表格
"""

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QGroupBox, QGridLayout,
    QStatusBar, QSizePolicy, QMessageBox, QSplitter, QFrame,
    QAbstractItemView, QPlainTextEdit
)
from PySide6.QtCore import Qt, QTimer, QDateTime
from PySide6.QtGui import QFont, QColor, QIcon, QImage, QPixmap

from serial_worker import SerialWorker, RecognitionResult, CHAR_MAP
from image_widget import ImageWidget
from bar_chart_widget import BarChartWidget
from hanzi_render import render_strokes
from hanzi_model import HanziRecognizer, points_to_seq_features

import time, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from multi_hanzi_widget import get_multi_hanzi_window
from chat_agent import ChatAgent

import numpy as np


def _char_to_gb_hex(ch):
    """汉字 → GB2312 4字符 hex (失败兜底 A1F5 = 全角问号)"""
    try:
        return ch.encode("gb2312").hex().upper()
    except (UnicodeEncodeError, LookupError):
        return "A1F5"


class MainWindow(QMainWindow):
    """上位机主窗口"""

    def __init__(self):
        super().__init__()

        # 串口 Worker
        self.worker = SerialWorker()
        self.worker.data_received.connect(self._on_data_received)
        self.worker.result_ready.connect(self._on_result_ready)
        self.worker.image_ready.connect(self._on_image_ready)
        self.worker.scores_ready.connect(self._on_scores_ready)
        self.worker.trajectory_ready.connect(self._on_trajectory_ready)
        self.worker.chat_ime_ready.connect(self._on_chat_ime_ready)
        self.worker.chat_send_ready.connect(self._on_chat_send_ready)
        self.worker.session_new.connect(lambda: self.chat_agent.clear_history())
        self.worker.chat_context_end.connect(self._on_chat_context_end)
        self.worker.test_progress.connect(self._on_test_progress)
        self.worker.test_detail.connect(self._on_test_detail)
        self.worker.test_result.connect(self._on_test_result)
        self.worker.connection_changed.connect(self._on_connection_changed)
        self.worker.error_occurred.connect(self._on_error)

        # 上下文累积缓冲区
        self._ctx_items = []

        # 汉字识别模型 — 双模型加载
        self.hanzi_models = {}
        self.hanzi_model = None
        base = os.path.join(os.path.dirname(__file__), '..', 'model_data')
        for name, path in [('ResNet18', os.path.join(base, 'hanzi_resnet18.pth')),
                            ('ViT', os.path.join(base, 'hanzi_vit.pth')),
                            ('Swin', os.path.join(base, 'hanzi_swin.pth')),
                            ('StrokeFormer', os.path.join(base, 'strokeformer.pth')),
                            ('TrajOnly', os.path.join(base, 'traj_only.pth'))]:
            if os.path.exists(path):
                m = HanziRecognizer(path)
                self.hanzi_models[name] = m
                print(f"[Hanzi] {name} loaded: {path}")
        if self.hanzi_models:
            # 默认用 Swin, 聊天的 IME 也用它
            self.hanzi_model = self.hanzi_models.get('Swin') or list(self.hanzi_models.values())[0]
            print(f"[Hanzi] Default model: Swin")
        else:
            print("[Hanzi] No model found in model_data/")

        # 多字汉字模式标志
        self.multi_hanzi_enabled = False

        # 聊天 Agent
        self.chat_agent = ChatAgent()

        # 历史记录
        self._history = []
        self._recognize_count = 0

        self._build_ui()

        # 填充模型选择框 (UI 构建后才能访问 cb_hanzi_model)
        for name in self.hanzi_models:
            self.cb_hanzi_model.addItem(name)
            print(f"[Hanzi] UI: added {name} to selector")
        # 默认选中 Swin
        if 'Swin' in self.hanzi_models:
            self.cb_hanzi_model.setCurrentText('Swin')

        # 刷新串口列表定时器
        self._port_timer = QTimer(self)
        self._port_timer.timeout.connect(self._refresh_ports)
        self._port_timer.start(2000)  # 每 2 秒刷新

        self._refresh_ports()

    # ==================== UI 构建 ====================

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(6)
        main_layout.setContentsMargins(8, 8, 8, 8)

        # --- 串口控制区 ---
        serial_group = QGroupBox("串口设置")
        serial_layout = QHBoxLayout(serial_group)

        serial_layout.addWidget(QLabel("端口:"))
        self.cb_port = QComboBox()
        self.cb_port.setMinimumWidth(100)
        serial_layout.addWidget(self.cb_port)

        serial_layout.addWidget(QLabel("波特率:"))
        self.cb_baud = QComboBox()
        self.cb_baud.addItems(["9600", "19200", "38400", "57600", "115200"])
        self.cb_baud.setCurrentText("115200")
        serial_layout.addWidget(self.cb_baud)

        self.btn_connect = QPushButton("连接")
        self.btn_connect.clicked.connect(self._toggle_connection)
        serial_layout.addWidget(self.btn_connect)

        self.btn_refresh = QPushButton("刷新")
        self.btn_refresh.clicked.connect(self._refresh_ports)
        serial_layout.addWidget(self.btn_refresh)

        serial_layout.addStretch()

        serial_layout.addWidget(QLabel("汉字模型:"))
        self.cb_hanzi_model = QComboBox()
        self.cb_hanzi_model.setMinimumWidth(100)
        self.cb_hanzi_model.currentTextChanged.connect(self._on_hanzi_model_changed)
        serial_layout.addWidget(self.cb_hanzi_model)

        self.lb_connection = QLabel("未连接")
        self.lb_connection.setStyleSheet("color: red; font-weight: bold;")
        serial_layout.addWidget(self.lb_connection)

        main_layout.addWidget(serial_group)

        # --- 主体区域: 图像 + 结果 + 图表 ---
        body_splitter = QSplitter(Qt.Horizontal)

        # 左侧: 28×28 图像 + 识别结果
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        # 图像预览区
        img_group = QGroupBox("图像预览")
        img_layout = QVBoxLayout(img_group)
        self.image_widget = ImageWidget()
        img_layout.addWidget(self.image_widget, alignment=Qt.AlignCenter)
        self.lb_hanzi_img = QLabel()
        self.lb_hanzi_img.setAlignment(Qt.AlignCenter)
        self.lb_hanzi_img.setMinimumSize(260, 260)
        self.lb_hanzi_img.setStyleSheet("background-color: black;")
        self.lb_hanzi_img.hide()
        img_layout.addWidget(self.lb_hanzi_img, alignment=Qt.AlignCenter)
        left_layout.addWidget(img_group)

        # 识别结果区
        result_group = QGroupBox("识别结果")
        result_layout = QVBoxLayout(result_group)

        self.lb_digit = QLabel("--")
        self.lb_digit.setFont(QFont("Microsoft YaHei", 72, QFont.Bold))
        self.lb_digit.setStyleSheet("color: #D32F2F;")
        self.lb_digit.setAlignment(Qt.AlignCenter)
        result_layout.addWidget(self.lb_digit)

        self.lb_info = QLabel("置信度: --\n模型: --\n耗时: --")
        self.lb_info.setFont(QFont("Microsoft YaHei", 11))
        self.lb_info.setAlignment(Qt.AlignCenter)
        result_layout.addWidget(self.lb_info)

        # Top-3 / Top-5 置信度排行
        top_group = QGroupBox("Top-K 置信度")
        top_layout = QVBoxLayout(top_group)
        self.lb_topk = QLabel("尚未识别")
        self.lb_topk.setFont(QFont("Microsoft YaHei", 10))
        top_layout.addWidget(self.lb_topk)
        left_layout.addWidget(result_group)
        left_layout.addWidget(top_group)

        body_splitter.addWidget(left_panel)

        # 右侧: 柱状图 + 控制按钮
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        chart_group = QGroupBox("Top-10 得分分布")
        chart_layout = QVBoxLayout(chart_group)
        self.bar_chart = BarChartWidget()
        chart_layout.addWidget(self.bar_chart)
        right_layout.addWidget(chart_group)

        # 控制按钮
        ctrl_group = QGroupBox("串口控制")
        ctrl_layout = QHBoxLayout(ctrl_group)

        self.btn_recognize = QPushButton("识别 (RECOGNIZE)")
        self.btn_recognize.clicked.connect(self._do_recognize)
        self.btn_recognize.setEnabled(False)
        self.btn_recognize.setMinimumHeight(40)
        ctrl_layout.addWidget(self.btn_recognize)

        self.btn_get_result = QPushButton("查询结果")
        self.btn_get_result.clicked.connect(lambda: self.worker.request_result())
        self.btn_get_result.setEnabled(False)
        ctrl_layout.addWidget(self.btn_get_result)

        self.btn_multi = QPushButton("多字识别")
        self.btn_multi.setCheckable(True)
        self.btn_multi.clicked.connect(self._toggle_multi_hanzi)
        self.btn_multi.setEnabled(False)
        self.btn_multi.setMinimumHeight(40)
        self.btn_multi.setStyleSheet("QPushButton:checked { background-color: #FF5722; color: white; }")
        ctrl_layout.addWidget(self.btn_multi)

        self.btn_clear = QPushButton("清除")
        self.btn_clear.clicked.connect(self._do_clear)
        self.btn_clear.setEnabled(False)
        ctrl_layout.addWidget(self.btn_clear)

        right_layout.addWidget(ctrl_group)

        # --- 自动化测试 ---
        test_group = QGroupBox("自动化测试 (TF卡)")
        test_layout = QVBoxLayout(test_group)

        btn_row = QHBoxLayout()
        self.btn_test_mnist = QPushButton("MNIST标准测试")
        self.btn_test_mnist.clicked.connect(lambda: (
            self.test_detail_text.clear(),
            self.worker.send_command("TEST_MNIST")
        ))
        self.btn_test_mnist.setEnabled(False)
        self.btn_test_mnist.setMinimumHeight(36)
        btn_row.addWidget(self.btn_test_mnist)

        self.btn_test_user = QPushButton("个人手写测试")
        self.btn_test_user.clicked.connect(lambda: (
            self.test_detail_text.clear(),
            self.worker.send_command("TEST_USER")
        ))
        self.btn_test_user.setEnabled(False)
        self.btn_test_user.setMinimumHeight(36)
        btn_row.addWidget(self.btn_test_user)

        self.lb_test_result = QLabel("未测试")
        self.lb_test_result.setAlignment(Qt.AlignCenter)
        btn_row.addWidget(self.lb_test_result)
        test_layout.addLayout(btn_row)

        self.test_detail_text = QPlainTextEdit()
        self.test_detail_text.setReadOnly(True)
        self.test_detail_text.setMaximumBlockCount(200)
        self.test_detail_text.setFont(QFont("Consolas", 9))
        test_layout.addWidget(self.test_detail_text)

        right_layout.addWidget(test_group)

        body_splitter.addWidget(right_panel)
        body_splitter.setSizes([400, 500])
        main_layout.addWidget(body_splitter)

        # --- 历史记录表格 ---
        hist_group = QGroupBox("识别历史")
        hist_layout = QVBoxLayout(hist_group)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["序号", "时间", "结果", "置信度", "模型", "耗时(us)", "Top-3"])
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        hist_layout.addWidget(self.table)

        main_layout.addWidget(hist_group)

        # --- 串口调试台 ---
        debug_group = QGroupBox("串口调试信息")
        debug_layout = QVBoxLayout(debug_group)
        self.debug_console = QPlainTextEdit()
        self.debug_console.setReadOnly(True)
        self.debug_console.setMaximumBlockCount(500)
        self.debug_console.setFont(QFont("Consolas", 9))
        debug_layout.addWidget(self.debug_console)
        main_layout.addWidget(debug_group)

        # --- 状态栏 ---
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.lb_status = QLabel("就绪")
        self.status_bar.addWidget(self.lb_status)
        self.lb_count = QLabel("累计识别: 0 次")
        self.status_bar.addPermanentWidget(self.lb_count)

    # ==================== 事件处理 ====================

    def _refresh_ports(self):
        """刷新串口列表"""
        ports = self.worker.available_ports()
        current = self.cb_port.currentText()
        self.cb_port.clear()
        self.cb_port.addItems(ports)
        if current in ports:
            self.cb_port.setCurrentText(current)

    def _toggle_connection(self):
        """连接/断开串口"""
        if self.worker.is_connected():
            self.worker.disconnect_port()
        else:
            port = self.cb_port.currentText()
            baud = int(self.cb_baud.currentText())
            if not port:
                QMessageBox.warning(self, "提示", "请先选择串口")
                return
            self.worker.connect_port(port, baud)

    def _do_recognize(self):
        """触发识别"""
        self.worker.request_recognize()
        self.status_bar.showMessage("已发送识别命令...", 2000)

    def _do_clear(self):
        """清除"""
        self.worker.request_clear()
        self.image_widget.show()
        self.lb_hanzi_img.hide()
        self.image_widget.clear()
        self.bar_chart.clear()
        self.lb_digit.setText("--")
        self.lb_info.setText("置信度: --\n模型: --\n耗时: --")
        self.lb_topk.setText("尚未识别")
        self.status_bar.showMessage("已清除", 2000)

    def _on_trajectory_ready(self, points: list):
        """收到 STM32 汉字轨迹 → 渲染 → 推理 → 显示"""
        if self.hanzi_model is None:
            self.status_bar.showMessage("汉字模型未加载", 3000)
            return

        self.status_bar.showMessage(f"收到 {len(points)} 个轨迹点, 推理中...")

        # 诊断: 检查轨迹数据
        valid = [(x, y) for x, y, p in points if p == 1]
        print(f"[Hanzi] points={len(points)} valid={len(valid)}")
        if valid:
            xs = [v[0] for v in valid]; ys = [v[1] for v in valid]
            print(f"[Hanzi] x:[{min(xs)},{max(xs)}] y:[{min(ys)},{max(ys)}]")

        # 渲染 128×128
        img_raw = render_strokes(points, canvas_size=128, thickness=3)

        # 轻高斯模糊模拟 CASIA 笔迹晕染
        from scipy.ndimage import gaussian_filter
        img_blur = gaussian_filter(img_raw.astype(np.float32), sigma=0.5)
        nz = (img_blur > 0.01).sum()
        print(f"[Hanzi] img128 non-zero: {nz}/{128*128} max={img_blur.max():.3f}")

        # 多字汉字模式
        if self.multi_hanzi_enabled:
            win = get_multi_hanzi_window()
            final_str, results = win.recognize(points)
            if final_str and results:
                model_name = "MultiHanzi"
                parts = [f"HANZI_MULTI_RESULT {model_name} {len(results)}"]
                for r in results:
                    gb = _char_to_gb_hex(r.char)
                    parts.append(f"{gb} {int(r.conf*100+0.5)}")
                self.worker.send_command(" ".join(parts))
                print(f"[Multi] Sent to STM32: {len(results)} chars")
            self.status_bar.showMessage("多字识别完成", 5000)
            return

        # 推理 — StrokeFormer/TrajOnly 走轨迹分支, 其他走纯图像
        if self.hanzi_model.model_type in ('strokeformer', 'traj_only'):
            seq_feat, seq_mask, seq_len = points_to_seq_features(points, max_len=768)
            print(f"[Hanzi] seq_len={seq_len}, feat_nonzero={seq_feat[:seq_len,0].max():.3f}")
            ids, chars, confs = self.hanzi_model.predict_with_traj(
                img_blur, seq_feat, seq_mask, top_k=5)
        else:
            ids, chars, confs = self.hanzi_model.predict(img_blur, top_k=5)

        if not ids:
            self.status_bar.showMessage("推理失败", 3000)
            return

        # 显示
        self._recognize_count += 1
        self.lb_count.setText(f"累计识别: {self._recognize_count} 次")

        if chars and chars[0] != f"ID:{ids[0]}":
            self.lb_digit.setText(chars[0])
        else:
            self.lb_digit.setText(f"U+{ids[0]:04X}")

        info = f"置信度: {confs[0]*100:.1f}%\n模型: Hanzi"
        self.lb_info.setText(info)

        # Top-5
        top_lines = []
        for i in range(len(ids)):
            label = chars[i] if chars[i] else f"ID:{ids[i]}"
            top_lines.append(f"Top{i+1}: {label}  {confs[i]*100:.1f}%")
        self.lb_topk.setText("\n".join(top_lines))

        # 显示 128×128 轨迹渲染图
        from PySide6.QtGui import QImage, QPixmap
        h, w = img_raw.shape
        # 显示用原图 (不用模糊版)
        img_disp = np.ascontiguousarray(img_raw)
        self._hanzi_img_bytes = img_disp.tobytes()
        qimg = QImage(self._hanzi_img_bytes, w, h, w, QImage.Format_Grayscale8)
        pixmap = QPixmap.fromImage(qimg)
        if pixmap.width() > 0:
            pixmap = pixmap.scaled(256, 256, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.lb_hanzi_img.setPixmap(pixmap)
        self.lb_hanzi_img.show()
        self.image_widget.hide()

        # 柱状图: 传入得分 + 字符标签
        nc = self.hanzi_model.num_classes if self.hanzi_model else 7356
        scores = [0.0] * nc
        labels = {}
        for idx, c in zip(ids, confs):
            if idx < nc:
                scores[idx] = c
        # 从 hanzi_model 获取所有字符标签用于柱状图 X 轴
        if self.hanzi_model.id_to_char:
            labels = {i: ch for i, ch in self.hanzi_model.id_to_char.items()}
        self.bar_chart.set_scores(scores, ids[0], labels)

        # 回传结果给 STM32: HANZI_RESULT <model> <gb_hex1> <conf_pct1> ...\r\n
        model_name = self.hanzi_model.model_type.replace(" ", "_")
        parts = [f"HANZI_RESULT {model_name}"]
        for i in range(min(5, len(ids))):
            gb = _char_to_gb_hex(chars[i] if i < len(chars) else "")
            conf_pct = int(confs[i] * 100 + 0.5)
            parts.append(f"{gb} {conf_pct}")
        self.worker.send_command(" ".join(parts))
        print(f"[Hanzi] Sent to STM32: {' '.join(parts[:4])}...")

        self.status_bar.showMessage(f"识别完成: {chars[0] if chars else f'U+{ids[0]:04X}'} [{self.hanzi_model.model_type}]", 5000)

    def _toggle_multi_hanzi(self, checked):
        self.multi_hanzi_enabled = checked
        if checked:
            win = get_multi_hanzi_window()
            win.show()
            win.raise_()
            self.status_bar.showMessage("多字汉字模式 (YOLO+Swin)", 3000)
        else:
            self.status_bar.showMessage("单字模式", 2000)

    def _on_chat_ime_ready(self, points):
        """聊天手写识别 → Top5 候选, 使用 Swin 模型"""
        print(f"[ChatIME] points={len(points)}")
        model = self.hanzi_models.get('Swin') or self.hanzi_model
        if model is None:
            return
        # 渲染 + 单字识别
        img_raw = render_strokes(points, canvas_size=128, thickness=3)
        from scipy.ndimage import gaussian_filter
        img_blur = gaussian_filter(img_raw.astype(np.float32), sigma=0.5)
        ids, chars, confs = model.predict(img_blur, top_k=5)
        # 构建 IME_RESULT (hex 统一补零到 4 字符)
        parts = [f"IME_RESULT {len(ids)}"]
        for i in range(len(ids)):
            gb = _char_to_gb_hex(chars[i])
            gb = gb.zfill(4)  # "21" → "0021"
            parts.append(f"{gb} {int(confs[i]*100+0.5)}")
        self.worker.send_command(" ".join(parts))

    def _on_chat_send_ready(self, msg_id, gb_hex):
        """STM32 发送聊天 → DeepSeek → 回复"""
        print(f"[ChatSend] msg_id={msg_id} hex={gb_hex[:20]}...")
        try:
            text = bytes.fromhex(gb_hex).decode("gb2312", errors="replace")
        except:
            text = "?"
        print(f"[ChatSend] text={text}")
        chunks = self.chat_agent.call_deepseek(text)
        print(f"[ChatSend] reply chunks={len(chunks)}, first={chunks[0][:30] if chunks else 'EMPTY'}...")
        self.worker.send_chat_reply(msg_id, chunks)

    def _on_chat_context_end(self):
        """STM32 发送完上下文，重建 ChatAgent.history"""
        items = self.worker._ctx_items
        if not items:
            self.status_bar.showMessage("上下文为空", 3000)
            return
        messages = self.chat_agent.reconstruct_from_context(items)
        self.chat_agent.set_history(messages)
        n_rounds = len(messages) // 2
        self.status_bar.showMessage(
            f"已恢复 {n_rounds} 轮对话上下文", 5000)
        print(f"[ChatContext] Rebuilt {len(messages)} messages from {len(items)} items")

    def _on_hanzi_model_changed(self, name):
        if name in self.hanzi_models:
            self.multi_hanzi_enabled = False
            self.btn_multi.setChecked(False)
            self.hanzi_model = self.hanzi_models[name]
            n_classes = self.hanzi_model.num_classes if self.hanzi_model else 0
            self.status_bar.showMessage(f"汉字模型: {name} ({n_classes}类)", 3000)

    def _on_connection_changed(self, connected: bool):
        """串口连接状态变化"""
        if connected:
            self.btn_connect.setText("断开")
            self.lb_connection.setText("已连接")
            self.lb_connection.setStyleSheet("color: green; font-weight: bold;")
            self.btn_recognize.setEnabled(True)
            self.btn_get_result.setEnabled(True)
            self.btn_clear.setEnabled(True)
            self.btn_multi.setEnabled(True)
            self.btn_test_mnist.setEnabled(True)
            self.btn_test_user.setEnabled(True)
            self.status_bar.showMessage(
                f"已连接 {self.cb_port.currentText()} "
                f"{self.cb_baud.currentText()} baud")
        else:
            self.btn_connect.setText("连接")
            self.lb_connection.setText("未连接")
            self.lb_connection.setStyleSheet("color: red; font-weight: bold;")
            self.btn_recognize.setEnabled(False)
            self.btn_get_result.setEnabled(False)
            self.btn_clear.setEnabled(False)
            self.btn_multi.setEnabled(False)
            self.btn_test_mnist.setEnabled(False)
            self.btn_test_user.setEnabled(False)

    def _on_result_ready(self, result: RecognitionResult):
        """识别结果就绪"""
        self._recognize_count += 1
        self.lb_count.setText(f"累计识别: {self._recognize_count} 次")

        # 大字显示
        from serial_worker import CHAR_MAP
        if result.label >= 0 and result.char != '?':
            self.lb_digit.setText(result.char)
        elif result.label >= 0:
            self.lb_digit.setText(str(result.label))
        else:
            self.lb_digit.setText("?")

        # 信息
        model_names = {0: "FNN", 1: "EMNIST", 2: "Hanzi"}
        model_name = model_names.get(result.model, "Unknown")
        info_text = (f"置信度: {result.confidence*100:.2f}%\n"
                     f"模型: {model_name}\n"
                     f"耗时: {result.time_us} us")
        self.lb_info.setText(info_text)

        # 添加到历史
        self._history.append(result)
        self._update_table()

        self.status_bar.showMessage(f"识别完成: {result.label}", 5000)

    def _on_image_ready(self, data: list):
        """图像数据就绪"""
        self.image_widget.show()
        self.lb_hanzi_img.hide()
        self.image_widget.set_data(data)

    def _on_scores_ready(self, scores: list):
        """得分数据就绪"""
        predicted = self._history[-1].label if self._history else -1
        self.bar_chart.set_scores(scores, predicted)

        # 更新 Top-3
        indexed = [(i, scores[i]) for i in range(len(scores))]
        indexed.sort(key=lambda x: x[1], reverse=True)
        from serial_worker import CHAR_MAP
        top3_text = "\n".join(
            f"Top{i+1}: {CHAR_MAP[idx] if idx < len(CHAR_MAP) else idx}  {conf*100:.1f}%"
            for i, (idx, conf) in enumerate(indexed[:3])
        )
        self.lb_topk.setText(top3_text)

    def _on_data_received(self, line: str):
        """原始数据接收 — 终端打印 + 显示在调试控制台"""
        print(f"[STM32] {line}")
        self.debug_console.appendPlainText(line)
        bar = self.debug_console.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_error(self, msg: str):
        """错误处理"""
        self.status_bar.showMessage(f"错误: {msg}", 10000)
        print(f"[ERROR] {msg}")

    def _on_test_progress(self, n, total):
        """自动化测试进度"""
        self.lb_test_result.setText(f"测试中... {n}/{total}")

    def _on_test_detail(self, idx, label, pred, status):
        """每条测试详情"""
        mark = "✓" if status == "ok" else "✗"
        line = f"  [{idx:02d}]  标签={label}  识别={pred}  {mark}"
        self.test_detail_text.appendPlainText(line)
        if status != "ok":
            # 高亮错误行
            cursor = self.test_detail_text.textCursor()
            cursor.movePosition(cursor.End)
            cursor.select(cursor.LineUnderCursor)
            fmt = cursor.charFormat()
            fmt.setForeground(QColor(200, 0, 0))  # 红色
            cursor.mergeCharFormat(fmt)

    def _on_test_result(self, model, total, correct, acc, avg_us):
        """自动化测试结果"""
        text = (f"{model}: {correct}/{total} "
                f"准确率={acc}% "
                f"平均={avg_us}us")
        self.lb_test_result.setText(text)
        self.status_bar.showMessage(f"测试完成: {text}", 10000)
        print(f"[Test] Result: {text}")

    def _update_table(self):
        """更新历史记录表格"""
        # 只显示最近 50 条
        recent = self._history[-50:]
        self.table.setRowCount(len(recent))

        for row, r in enumerate(recent):
            items = [
                QTableWidgetItem(str(row + 1)),
                QTableWidgetItem(r.timestamp or time.strftime("%H:%M:%S")),
                QTableWidgetItem(r.char if r.char != '?' else str(r.label)),
                QTableWidgetItem(f"{r.confidence*100:.1f}%"),
                QTableWidgetItem({0: "FNN", 1: "EMNIST"}.get(r.model, "?")),
                QTableWidgetItem(str(r.time_us)),
                QTableWidgetItem(""),
            ]

            # 置信度高亮
            if r.confidence > 0.8:
                items[3].setForeground(QColor(0, 150, 0))  # 绿
            elif r.confidence < 0.4:
                items[3].setForeground(QColor(200, 0, 0))  # 红

            for col, item in enumerate(items):
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, col, item)

        # 滚动到最新
        if recent:
            self.table.scrollToBottom()


if __name__ == '__main__':
    import sys
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
