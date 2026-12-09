"""
串口通信工作线程
封装 QSerialPort 的异步读写，通过信号与主线程通信
"""

from PySide6.QtCore import QObject, Signal, QMutex, QTimer
from PySide6.QtSerialPort import QSerialPort, QSerialPortInfo
from dataclasses import dataclass
from typing import Optional
import time


@dataclass
class RecognitionResult:
    """识别结果数据结构"""
    label: int = -1
    char: str = "?"
    confidence: float = 0.0
    model: int = 0          # 0=FNN, 1=EMNIST
    time_us: int = 0
    image: list = None       # 784 float values
    scores: list = None      # 10 or 62 float values
    timestamp: str = ""


CHAR_MAP = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


class SerialWorker(QObject):
    """串口通信 Worker，运行在主线程 (通过定时器轮询)"""

    # 信号
    data_received = Signal(str)         # 原始数据行
    result_ready = Signal(object)       # RecognitionResult
    image_ready = Signal(list)          # 784 float list
    scores_ready = Signal(list)         # 10 or 62 float list
    trajectory_ready = Signal(list)     # [(x,y,pen_state),...] list
    chat_ime_ready = Signal(list)       # 聊天手写输入请求
    chat_send_ready = Signal(int, str)  # 聊天发送 (msg_id, gb_hex)
    session_new = Signal()              # CHAT_SESSION_NEW — 新建会话
    chat_context_begin = Signal(int)    # CHAT_CONTEXT_BEGIN <N>
    chat_context_item = Signal(int, str, str)  # CHAT_CONTEXT_ITEM <idx> <role> <hex>
    chat_context_end = Signal()         # CHAT_CONTEXT_END
    test_progress = Signal(int, int)    # TEST_PROGRESS <n> <total>
    test_detail = Signal(int, int, int, str)  # TEST_DETAIL <idx> <label> <pred> <ok/FAIL>
    test_result = Signal(str, int, int, int, int)  # TEST_RESULT <model> <tot> <correct> <acc> <us>
    connection_changed = Signal(bool)   # 连接状态
    error_occurred = Signal(str)        # 错误信息

    def __init__(self, parent=None):
        super().__init__(parent)
        self.serial = QSerialPort(self)
        self.serial.setBaudRate(115200)
        self.serial.readyRead.connect(self._on_ready_read)
        self._chat_ime_pending = False

        self._rx_buffer = ""
        self._raw_buf = b""           # 二进制数据暂存
        self._pending_traj_count = 0
        self._pending_scores = []
        self._last_result = RecognitionResult()
        self._model_names = {0: "FNN", 1: "EMNIST", 2: "Hanzi"}

        # 聊天上下文同步
        self._ctx_items = []  # 累积 CHAT_CONTEXT_ITEM

        # 响应驱动的命令链: RECOGNIZE → GET_IMAGE → GET_SCORE
        self._cmd_chain = []        # 待发送的命令列表
        self._cmd_timer = QTimer(self)
        self._cmd_timer.timeout.connect(self._send_next_cmd)
        self._cmd_timer.start(80)   # 80ms 检查一次是否有待发送命令

    def _send_next_cmd(self):
        """发送命令链中的下一个命令（由定时器驱动，或响应到达时触发）"""
        if self._cmd_chain and self.serial.isOpen():
            cmd = self._cmd_chain.pop(0)
            print(f"[CmdChain] sending: {cmd[:40]}... (remaining={len(self._cmd_chain)})")
            self.send_command(cmd)

    # ---- 公共接口 ----

    def available_ports(self) -> list:
        """获取可用串口列表"""
        return [p.portName() for p in QSerialPortInfo.availablePorts()]

    def connect_port(self, port: str, baud: int = 115200) -> bool:
        """连接串口"""
        if self.serial.isOpen():
            self.serial.close()

        self.serial.setPortName(port)
        self.serial.setBaudRate(baud)

        if self.serial.open(QSerialPort.ReadWrite):
            self.connection_changed.emit(True)
            return True
        else:
            self.error_occurred.emit(f"无法打开串口 {port}: {self.serial.errorString()}")
            return False

    def disconnect_port(self):
        """断开串口"""
        if self.serial.isOpen():
            self.serial.close()
        self.connection_changed.emit(False)

    def is_connected(self) -> bool:
        return self.serial.isOpen()

    def send_command(self, cmd: str):
        """发送命令 (如 RECOGNIZE, GET_RESULT 等)"""
        if not self.serial.isOpen():
            self.error_occurred.emit("串口未打开")
            return
        data = cmd.encode('ascii') + b'\r\n'
        n = self.serial.write(data)
        # Qt QSerialPort 在 Windows 上使用异步 I/O, write() 只入缓冲
        # 必须 waitForBytesWritten 确保数据真正从 USB 发出
        if not self.serial.waitForBytesWritten(200):
            print(f"[CmdChain] WARNING: waitForBytesWritten timeout for {cmd[:30]}...")
        else:
            print(f"[CmdChain] wrote {n}/{len(data)} bytes OK: {cmd[:30]}...")

    def send_chat_reply(self, msg_id, hex_chunks):
        """发送 AI 回复分包给 STM32, 用命令队列逐个发送保证不丢帧"""
        if not self.serial.isOpen():
            print("[CmdChain] ERROR: serial not open, reply dropped!")
            return
        self._cmd_chain.append(f"CHAT_REPLY_BEGIN {msg_id}")
        for seq, chunk in enumerate(hex_chunks):
            self._cmd_chain.append(f"CHAT_REPLY_CHUNK {msg_id} {seq} {chunk}")
        self._cmd_chain.append(f"CHAT_REPLY_END {msg_id}")
        print(f"[CmdChain] reply queued: {len(hex_chunks)} chunks for msg_id={msg_id}, chain_len={len(self._cmd_chain)}")

    def request_recognize(self):
        """触发识别流程: RECOGNIZE -> GET_IMAGE -> GET_SCORE"""
        self._cmd_chain = ["RECOGNIZE"]

    def request_result(self):
        """请求最近一次结果"""
        self.send_command("GET_RESULT")

    def request_clear(self):
        """请求清除"""
        self.send_command("CLEAR")
        self._last_result = RecognitionResult()

    # ---- 内部方法 ----

    def _on_ready_read(self):
        """串口数据就绪 — ASCII行 + 二进制轨迹帧混合处理"""
        # 二进制轨迹读取模式
        if self._pending_traj_count > 0:
            # 先消费上次遗留的 raw bytes
            if self._raw_buf:
                available = bytes(self.serial.readAll())
                self._raw_buf += available
            else:
                self._raw_buf = bytes(self.serial.readAll())
            needed = self._pending_traj_count * 5
            if len(self._raw_buf) >= needed:
                raw = self._raw_buf[:needed]
                self._raw_buf = self._raw_buf[needed:]
                self._parse_trajectory(raw)
            return

        # 先读原始字节, 查找 TRAJ 头避免二进制数据被 ASCII 解码破坏
        raw = bytes(self.serial.readAll())
        # 找 "TRAJ " 模式 — 如果存在, 只解码前面的部分
        traj_pos = raw.find(b'TRAJ ')
        if traj_pos >= 0:
            # TRAJ 之前的数据正常走 ASCII 管线
            if traj_pos > 0:
                prefix = raw[:traj_pos].decode('ascii', errors='replace')
                self._rx_buffer += prefix
                self._flush_lines()
            # 找 \r\n 确定 TRAJ 头结束位置
            nl = raw.find(b'\r\n', traj_pos)
            if nl >= 0:
                header = raw[traj_pos:nl].decode('ascii', errors='replace').strip()
                self.data_received.emit(header)
                self._parse_line(header)
                # 二进制数据从 \r\n 之后开始, 放回 buffer
                if nl + 2 < len(raw):
                    self._raw_buf = raw[nl + 2:]
            return

        # 普通 ASCII 行
        text = raw.decode('ascii', errors='replace')
        self._rx_buffer += text
        self._flush_lines()

    def _flush_lines(self):
        while '\r\n' in self._rx_buffer:
            idx = self._rx_buffer.index('\r\n')
            line = self._rx_buffer[:idx].strip()
            self._rx_buffer = self._rx_buffer[idx + 2:]
            if line:
                self.data_received.emit(line)
                self._parse_line(line)

    def _parse_trajectory(self, raw: bytes):
        """解析二进制轨迹帧 (N×5 bytes), 间隙 >30px 自动插入抬笔"""
        import struct, math
        points = []
        prev_x, prev_y = None, None
        for i in range(0, len(raw), 5):
            x = struct.unpack('<h', raw[i:i+2])[0]
            y = struct.unpack('<h', raw[i+2:i+4])[0]
            pen = raw[i+4]
            # 检测笔画间间隙: 距离 >20px 或方向突变 >120° → 插 pen=0
            if pen == 1 and prev_x is not None:
                dist = math.hypot(x - prev_x, y - prev_y)
                if dist > 20:
                    points.append((prev_x, prev_y, 0))
            points.append((x, y, pen))
            if pen == 1:
                prev_x, prev_y = x, y
            else:
                prev_x, prev_y = None, None
        if self._chat_ime_pending:
            self.chat_ime_ready.emit(points)
            self._chat_ime_pending = False
        else:
            self.trajectory_ready.emit(points)
        self._pending_traj_count = 0

    def _parse_kv_pairs(self, data: str) -> dict:
        """解析 key=value,key=value,... 格式的字符串"""
        result = {}
        for item in data.split(','):
            if '=' in item:
                k, v = item.split('=', 1)
                result[k.strip()] = v.strip()
        return result

    def _parse_line(self, line: str):
        """解析串口返回的数据行"""
        try:
            if line.startswith("RECOGNIZE "):
                kv = self._parse_kv_pairs(line[10:])
                self._last_result.label = int(kv.get('label', kv.get('digit', -1)))
                self._last_result.char = kv.get('char', '?')
                self._last_result.confidence = float(kv.get('conf', 0))
                self._last_result.model = int(kv.get('model', 0))
                self._last_result.time_us = int(kv.get('time_us', 0))
                self._last_result.timestamp = time.strftime("%H:%M:%S")
                self.result_ready.emit(self._last_result)
                # 响应链: 收到识别结果后 → 请求图像
                if "GET_IMAGE" not in self._cmd_chain:
                    self._cmd_chain.append("GET_IMAGE")

            elif line.startswith("RESULT "):
                kv = self._parse_kv_pairs(line[7:])
                self._last_result.label = int(kv.get('label', kv.get('digit', -1)))
                self._last_result.char = kv.get('char', '?')
                self._last_result.confidence = float(kv.get('conf', 0))
                self._last_result.model = int(kv.get('model', 0))
                self._last_result.time_us = int(kv.get('time_us', 0))
                self._last_result.timestamp = time.strftime("%H:%M:%S")
                self.result_ready.emit(self._last_result)
                # 响应链: 收到结果后 → 请求图像和得分
                if "GET_IMAGE" not in self._cmd_chain:
                    self._cmd_chain.append("GET_IMAGE")

            elif line.startswith("IMAGE "):
                data_str = line[6:]
                floats = [float(v) for v in data_str.split(',') if v]
                if len(floats) == 784:
                    self._last_result.image = floats
                    self.image_ready.emit(floats)
                    # 响应链: 图像收到后 → 请求得分
                    if "GET_SCORE" not in self._cmd_chain:
                        self._cmd_chain.append("GET_SCORE")

            elif line.startswith("SCORE "):
                data_str = line[6:]
                num_classes = 62 if self._last_result.model == 1 else 10
                scores = [0.0] * num_classes
                for item in data_str.split(','):
                    if '=' in item:
                        k, v = item.split('=')
                        idx = int(k)
                        if 0 <= idx < num_classes:
                            scores[idx] = float(v)
                self._last_result.scores = scores
                self.scores_ready.emit(scores)

            elif line.startswith("TRAJ "):
                # 轨迹二进制帧头: "TRAJ 847" → 触发 N×5 bytes 读取
                self._pending_traj_count = int(line.split()[1])

            elif line.startswith("CHAT_SEND"):
                # STM32 发送聊天文本
                parts = line.split()
                if len(parts) >= 3:
                    msg_id = int(parts[1])
                    gb_hex = parts[2]
                    self.chat_send_ready.emit(msg_id, gb_hex)

            elif line.startswith("CHAT_SESSION_NEW"):
                # STM32 新建会话 → PC清空history
                self.session_new.emit()

            elif line.startswith("CHAT_CONTEXT_BEGIN"):
                # STM32 开始发送上下文
                parts = line.split()
                count = int(parts[1]) if len(parts) > 1 else 0
                self._ctx_items = []
                self.chat_context_begin.emit(count)

            elif line.startswith("CHAT_CONTEXT_ITEM"):
                # STM32 发送一条上下文 "CHAT_CONTEXT_ITEM <idx> <U/A> <hex>"
                parts = line.split(None, 3)
                if len(parts) >= 4:
                    try:
                        idx = int(parts[1])
                        role = parts[2]
                        gb_hex = parts[3]
                        self._ctx_items.append((idx, role, gb_hex))
                        self.chat_context_item.emit(idx, role, gb_hex)
                    except ValueError:
                        pass

            elif line.startswith("CHAT_CONTEXT_END"):
                # STM32 上下文发送完毕
                self.chat_context_end.emit()

            elif line.startswith("OK CHAT_IME"):
                # 聊天手写输入 → 请求轨迹
                self._chat_ime_pending = True
                self._cmd_chain.append("GET_TRAJECTORY")

            elif line.startswith("OK HANZI_PENDING"):
                # 汉字模式已就绪 → 请求轨迹
                self._chat_ime_pending = False
                self._cmd_chain.append("GET_TRAJECTORY")

            elif line.startswith("TEST_DETAIL"):
                parts = line.split()
                if len(parts) >= 5:
                    self.test_detail.emit(
                        int(parts[1]), int(parts[2]),       # idx, label
                        int(parts[3]), parts[4])             # pred, ok/FAIL

            elif line.startswith("TEST_PROGRESS"):
                parts = line.split()
                if len(parts) >= 3:
                    self.test_progress.emit(int(parts[1]), int(parts[2]))

            elif line.startswith("TEST_RESULT"):
                parts = line.split()
                if len(parts) >= 6:
                    self.test_result.emit(
                        parts[1],                          # MNIST/USER
                        int(parts[2]), int(parts[3]),       # total, correct
                        int(parts[4]), int(parts[5])        # acc_pct, avg_us
                    )

            elif line.startswith("OK "):
                pass

            elif line.startswith("ERROR "):
                self.error_occurred.emit(line)

        except Exception as e:
            self.error_occurred.emit(f"解析错误: {e} -> {line}")
