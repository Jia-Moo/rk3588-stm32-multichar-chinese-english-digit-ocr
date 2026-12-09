from __future__ import annotations

import math
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable

import serial
from serial.tools import list_ports

from image_pipeline import save_digit_debug
from model_service import ModelService
from protocol import (
    build_hanzi_multi_result_line,
    build_hanzi_result_line,
    build_top_items,
    classify_line,
    decode_gb_hex,
    encode_gb_hex,
    parse_image_payload,
    parse_recognize_result,
    parse_score_payload,
)
from state_store import StateStore
from web_chat_agent import ChatAgent


EventEmitter = Callable[[dict[str, Any]], None]
BASE_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = BASE_DIR / "runtime"


class SerialBridge:
    def __init__(self, emit_event: EventEmitter) -> None:
        self.emit_event = emit_event
        self.state = StateStore()
        self.model_service = ModelService(RUNTIME_DIR)
        self.chat_agent = ChatAgent()
        self._lock = threading.RLock()
        self._send_cv = threading.Condition(self._lock)
        self._serial: serial.Serial | None = None
        self._stop_event = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._sender_thread: threading.Thread | None = None
        self._send_queue: list[str] = []
        self._line_buffer = bytearray()
        self._raw_buf = bytearray()
        self._pending_traj_points = 0
        self._pending_traj_bytes = 0
        self._pending_hanzi = False
        self._chat_ime_pending = False
        self._hanzi_session_active = False
        self._last_result_model = 0
        self._multi_mode = False
        self._ctx_items: list[tuple[int, str, str]] = []
        self.state.update(
            selected_model=self.model_service.selected,
            available_models=self.model_service.available,
            multi_mode=self._multi_mode,
            chat_status=self._build_chat_status(),
        )

    def get_status(self) -> dict[str, Any]:
        status = self.state.snapshot()
        status["lan_url"] = f"http://{self._detect_local_ip()}:8000"
        return status

    def _detect_local_ip(self) -> str:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("8.8.8.8", 80))
                return sock.getsockname()[0]
        except Exception:
            return "127.0.0.1"

    def _emit_status(self) -> None:
        self.emit_event(self.get_status())

    def _emit_event(self, payload: dict[str, Any]) -> None:
        self.emit_event(payload)

    def _emit_serial_log(self, direction: str, line: str, level: str = "info", protocol: str = "raw", note: str = "") -> None:
        self.state.count_line(direction)
        self._emit_event(
            {
                "type": "serial_log",
                "timestamp": time.strftime("%H:%M:%S"),
                "direction": direction,
                "line": line,
                "level": level,
                "protocol": protocol,
                "note": note,
            }
        )

    def _build_chat_status(self, last_user_text: str = "", last_reply_text: str = "", last_error: str = "") -> dict[str, Any]:
        agent_status = self.chat_agent.get_status()
        return {
            "configured": bool(agent_status["configured"]),
            "model": agent_status["model"],
            "base_url": agent_status["base_url"],
            "history_count": max(len(self.chat_agent.history) - 1, 0),
            "last_user_text": last_user_text,
            "last_reply_text": last_reply_text,
            "last_error": last_error,
        }

    def list_ports(self) -> list[str]:
        ports = sorted(port.device for port in list_ports.comports())
        self.state.update(ports=ports)
        return ports

    def open_serial(self, port: str, baudrate: int) -> tuple[bool, str]:
        target = port.strip()
        if not target:
            return False, "Port cannot be empty."

        self.close_serial()

        try:
            serial_obj = serial.Serial(
                port=target,
                baudrate=baudrate,
                timeout=0.1,
                write_timeout=0.5,
            )
        except Exception as exc:
            self.state.update(connected=False, last_error=str(exc))
            self._emit_status()
            return False, str(exc)

        with self._lock:
            self._serial = serial_obj
            self._stop_event = threading.Event()
            self._send_queue.clear()
            self._line_buffer.clear()
            self._raw_buf.clear()
            self._pending_traj_points = 0
            self._pending_traj_bytes = 0
            self._pending_hanzi = False
            self._chat_ime_pending = False
            self._hanzi_session_active = False
            self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._sender_thread = threading.Thread(target=self._sender_loop, daemon=True)
            self._reader_thread.start()
            self._sender_thread.start()

        self.state.update(
            connected=True,
            port=target,
            baudrate=baudrate,
            last_error="",
        )
        self._emit_status()
        self._emit_serial_log("sys", f"Serial connected: {target} @ {baudrate}", protocol="system")
        return True, f"Connected to {target} @ {baudrate}"

    def close_serial(self) -> None:
        with self._lock:
            self._stop_event.set()
            serial_obj = self._serial
            self._serial = None
            self._send_queue.clear()
            self._line_buffer.clear()
            self._raw_buf.clear()
            self._pending_traj_points = 0
            self._pending_traj_bytes = 0
            self._pending_hanzi = False
            self._chat_ime_pending = False
            self._hanzi_session_active = False

        if serial_obj is not None:
            try:
                serial_obj.close()
            except Exception:
                pass

        self.state.update(
            connected=False,
            port="",
        )
        self._emit_status()

    def send_command(self, command: str) -> tuple[bool, str]:
        line = command.strip()
        if not line:
            return False, "Command cannot be empty."
        if self._serial is None:
            return False, "Serial is not connected."

        with self._send_cv:
            self._send_queue.append(line)
            self._send_cv.notify()
        return True, f"Queued: {line}"

    def select_model(self, name: str) -> dict[str, Any]:
        status = self.model_service.select(name)
        self._multi_mode = False
        self.state.update(
            selected_model=status["selected"],
            available_models=status["available"],
            multi_mode=False,
        )
        self._emit_status()
        return self.get_status()

    def set_multi_mode(self, enabled: bool) -> dict[str, Any]:
        self._multi_mode = bool(enabled)
        self.state.update(multi_mode=self._multi_mode)
        self._emit_status()
        return self.get_status()

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            serial_obj = self._serial
            if serial_obj is None:
                return
            try:
                if self._pending_traj_bytes > 0:
                    self._read_trajectory_bytes(serial_obj)
                    continue

                chunk = serial_obj.read(serial_obj.in_waiting or 1)
                if not chunk:
                    continue
                self.state.mark_rx(len(chunk))
                self._line_buffer.extend(chunk)
                self._consume_lines()
            except Exception as exc:
                self.state.update(connected=False, last_error=str(exc))
                self._emit_serial_log("err", f"Serial reader stopped: {exc}", level="error", protocol="system")
                self._emit_status()
                self.close_serial()
                return

    def _read_trajectory_bytes(self, serial_obj: serial.Serial) -> None:
        need = self._pending_traj_bytes - len(self._raw_buf)
        if need > 0:
            chunk = serial_obj.read(need)
            if chunk:
                self.state.mark_rx(len(chunk))
                self._raw_buf.extend(chunk)
        if len(self._raw_buf) < self._pending_traj_bytes:
            return
        raw = bytes(self._raw_buf[:self._pending_traj_bytes])
        del self._raw_buf[:self._pending_traj_bytes]
        points = self._parse_trajectory(raw)
        self._pending_traj_points = 0
        self._pending_traj_bytes = 0
        self._handle_hanzi_trajectory(points)
        if self._line_buffer:
            self._consume_lines()

    def _sender_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._send_cv:
                while not self._send_queue and not self._stop_event.is_set():
                    self._send_cv.wait(timeout=0.1)
                if self._stop_event.is_set():
                    return
                line = self._send_queue.pop(0)

            serial_obj = self._serial
            if serial_obj is None:
                continue

            try:
                payload = (line + "\r\n").encode("ascii", errors="replace")
                serial_obj.write(payload)
                serial_obj.flush()
                self.state.mark_tx(len(payload))
                self._emit_serial_log("tx", line, protocol="command")
                self._emit_status()
                time.sleep(0.08)
            except Exception as exc:
                self.state.update(connected=False, last_error=str(exc))
                self._emit_serial_log("err", f"Serial write failed: {exc}", level="error", protocol="system")
                self._emit_status()
                self.close_serial()
                return

    def _consume_lines(self) -> None:
        while b"\r\n" in self._line_buffer and self._pending_traj_bytes == 0:
            line_bytes, remainder = self._line_buffer.split(b"\r\n", 1)
            self._line_buffer = bytearray(remainder)
            line = line_bytes.decode("ascii", errors="replace").strip()
            if not line:
                continue
            info = classify_line(line)
            self._emit_serial_log("rx", info["line"], level=info["level"], protocol=info["protocol"], note=info["note"])
            self._handle_protocol_line(line, info["protocol"])

    def _handle_protocol_line(self, line: str, protocol: str) -> None:
        if self._hanzi_session_active and protocol in ("recognize_result", "result", "image", "score"):
            self._emit_serial_log("sys", f"Ignored stale digit pipeline line during hanzi session: {line[:64]}", protocol="hanzi_guard")
            return

        if protocol in ("recognize_result", "result"):
            parsed = parse_recognize_result(line)
            if parsed is None:
                return
            self._last_result_model = parsed["model"]
            self.state.update(
                current_result=parsed,
                recognize_count=self.get_status()["recognize_count"] + 1,
            )
            history_row = {
                "time": time.strftime("%H:%M:%S"),
                "result": parsed["char"],
                "confidence": round(parsed["confidence"] * 100.0, 2),
                "model": parsed["model_name"],
                "time_us": parsed["time_us"],
                "top3": "",
            }
            self.state.append_history(history_row)
            self._emit_event({"type": "digit_result", "result": parsed})
            self._emit_event({"type": "history_update", "history": self.get_status()["history"]})
            self._emit_status()
            self.send_command("GET_IMAGE")
            return

        if protocol == "image":
            image_data = parse_image_payload(line)
            if not image_data:
                return
            image_url = save_digit_debug(RUNTIME_DIR, image_data)
            self.state.update(current_image={"url": image_url})
            self._emit_event({"type": "digit_image", "url": image_url})
            self._emit_status()
            self.send_command("GET_SCORE")
            return

        if protocol == "score":
            num_classes = 62 if self._last_result_model == 1 else 10
            scores = parse_score_payload(line, num_classes)
            top_items = build_top_items(scores, max_items=10)
            top3_text = "\n".join(f"Top{i + 1}: {item['label']}  {item['percent']:.1f}%" for i, item in enumerate(top_items[:3]))
            history = self.get_status()["history"]
            if history:
                history[-1]["top3"] = top3_text
                self.state.update(history=history)
            self.state.update(current_scores=scores, current_topk=top_items)
            self._emit_event({"type": "score_update", "scores": top_items})
            self._emit_event({"type": "history_update", "history": self.get_status()["history"]})
            self._emit_status()
            return

        if protocol == "test_progress":
            self.state.append_test_detail(line)
            self._emit_event({"type": "test_progress", "line": line})
            self._emit_status()
            return

        if protocol == "test_detail":
            self.state.append_test_detail(line)
            self._emit_event({"type": "test_detail", "line": line})
            self._emit_status()
            return

        if protocol == "test_result":
            self.state.set_test_summary(line)
            self.state.append_test_detail(line)
            self._emit_event({"type": "test_result", "line": line})
            self._emit_status()
            return

        if protocol == "ok_hanzi_pending":
            self._pending_hanzi = True
            self._hanzi_session_active = True
            self._emit_serial_log("sys", "Hanzi pending received; requesting trajectory", protocol="hanzi_flow")
            self.send_command("GET_TRAJECTORY")
            return

        if protocol == "ok_chat_ime":
            self._chat_ime_pending = True
            self._emit_serial_log("sys", "Chat IME pending received; requesting trajectory", protocol="chat_flow")
            self.send_command("GET_TRAJECTORY")
            return

        if protocol == "traj_header":
            parts = line.split()
            if len(parts) >= 2:
                self._pending_traj_points = int(parts[1])
                self._pending_traj_bytes = self._pending_traj_points * 5
                self._raw_buf.clear()
                self._emit_serial_log("sys", f"Trajectory header received: {self._pending_traj_points} points", protocol="hanzi_flow")
                if self._line_buffer:
                    preload = bytes(self._line_buffer[:self._pending_traj_bytes])
                    self._raw_buf.extend(preload)
                    del self._line_buffer[: len(preload)]
            return

        if protocol == "chat_send":
            self._handle_chat_send(line)
            return

        if protocol == "chat_session_new":
            self.chat_agent.clear_history()
            self.state.update(chat_status=self._build_chat_status())
            self._emit_serial_log("sys", "Chat session reset by STM32", protocol="chat_flow")
            self._emit_status()
            return

        if protocol == "chat_context_begin":
            self._ctx_items.clear()
            self._emit_serial_log("sys", line, protocol="chat_context")
            return

        if protocol == "chat_context_item":
            self._handle_chat_context_item(line)
            return

        if protocol == "chat_context_end":
            self._handle_chat_context_end()
            return

    def _parse_trajectory(self, raw: bytes) -> list[tuple[int, int, int]]:
        points: list[tuple[int, int, int]] = []
        prev_x = None
        prev_y = None
        for offset in range(0, len(raw), 5):
            x, y = struct.unpack("<hh", raw[offset:offset + 4])
            pen = raw[offset + 4]
            if pen == 1 and prev_x is not None:
                dist = math.hypot(x - prev_x, y - prev_y)
                if dist > 20:
                    points.append((prev_x, prev_y, 0))
            points.append((x, y, pen))
            if pen == 1:
                prev_x, prev_y = x, y
            else:
                prev_x, prev_y = None, None
        return points

    def _handle_hanzi_trajectory(self, points: list[tuple[int, int, int]]) -> None:
        if self._chat_ime_pending:
            self._chat_ime_pending = False
            self._emit_serial_log("sys", f"Chat IME trajectory decoded: {len(points)} points", protocol="chat_flow")
            threading.Thread(target=self._run_chat_ime, args=(points,), daemon=True).start()
            return
        if not self._pending_hanzi:
            self._emit_serial_log("rx", f"Unhandled trajectory with {len(points)} points", protocol="traj")
            return
        self._pending_hanzi = False
        self._emit_serial_log("sys", f"Trajectory decoded: {len(points)} points", protocol="hanzi_flow")
        worker = self._run_multi_hanzi if self._multi_mode else self._run_single_hanzi
        threading.Thread(target=worker, args=(points,), daemon=True).start()

    def _run_single_hanzi(self, points: list[tuple[int, int, int]]) -> None:
        try:
            result = self.model_service.recognize_single(points)
            top_items = [
                {
                    "index": item["id"],
                    "label": item["char"],
                    "score": item["conf"] / 100.0,
                    "percent": item["conf"],
                }
                for item in result["candidates"]
            ]
            self.state.update(
                hanzi_candidates=result["candidates"],
                hanzi_result=result,
                current_topk=top_items,
                current_result={
                    "label": result["candidates"][0]["id"] if result["candidates"] else -1,
                    "char": result["candidates"][0]["char"] if result["candidates"] else "?",
                    "confidence": (result["candidates"][0]["conf"] / 100.0) if result["candidates"] else 0.0,
                    "model_name": result["model_name"],
                    "time_us": int(result["time_ms"] * 1000.0),
                },
                recognize_count=self.get_status()["recognize_count"] + 1,
            )
            history_row = {
                "time": time.strftime("%H:%M:%S"),
                "result": result["candidates"][0]["char"] if result["candidates"] else "?",
                "confidence": result["candidates"][0]["conf"] if result["candidates"] else 0.0,
                "model": result["model_name"],
                "time_us": int(result["time_ms"] * 1000.0),
                "top3": "\n".join(
                    f"Top{i + 1}: {item['char']}  {item['conf']:.1f}%"
                    for i, item in enumerate(result["candidates"][:3])
                ),
            }
            self.state.append_history(history_row)
            self._emit_event({"type": "hanzi_result", **result})
            self._emit_event({"type": "score_update", "scores": top_items})
            self._emit_event({"type": "history_update", "history": self.get_status()["history"]})
            self._emit_event({"type": "hanzi_preview", "previews": result["previews"]})
            send_line = build_hanzi_result_line(result["model_type"], result["candidates"])
            self.send_command(send_line)
            self._hanzi_session_active = False
            self._emit_status()
        except Exception as exc:
            self._hanzi_session_active = False
            self.state.update(last_error=str(exc))
            self._emit_serial_log("err", f"Hanzi recognition failed: {exc}", level="error", protocol="hanzi")
            self._emit_status()

    def _run_multi_hanzi(self, points: list[tuple[int, int, int]]) -> None:
        try:
            result = self.model_service.recognize_multi(points)
            self.state.update(multi_hanzi_result=result)
            self._emit_event({"type": "multi_hanzi_result", **result})
            send_line = build_hanzi_multi_result_line(result["model_name"], result["items"])
            self.send_command(send_line)
            self._hanzi_session_active = False
            self._emit_status()
        except Exception as exc:
            self._hanzi_session_active = False
            self.state.update(last_error=str(exc))
            self._emit_serial_log("err", f"Multi-hanzi recognition failed: {exc}", level="error", protocol="multi_hanzi")
            self._emit_status()

    def _run_chat_ime(self, points: list[tuple[int, int, int]]) -> None:
        try:
            result = self.model_service.recognize_chat_ime(points)
            parts = [f"IME_RESULT {len(result['candidates'])}"]
            for item in result["candidates"]:
                gb = encode_gb_hex(item["char"]).zfill(4)
                parts.append(f"{gb} {int(item['conf'] + 0.5)}")
            line = " ".join(parts)
            self.send_command(line)
            self._emit_serial_log("sys", f"IME_RESULT queued with {len(result['candidates'])} candidates", protocol="chat_flow")
            self.state.update(chat_status=self._build_chat_status())
            self._emit_status()
        except Exception as exc:
            self.state.update(last_error=str(exc), chat_status=self._build_chat_status(last_error=str(exc)))
            self._emit_serial_log("err", f"Chat IME failed: {exc}", level="error", protocol="chat_flow")
            self._emit_status()

    def _handle_chat_send(self, line: str) -> None:
        parts = line.split(maxsplit=2)
        if len(parts) < 3:
            self._emit_serial_log("err", f"Malformed CHAT_SEND: {line}", level="error", protocol="chat_flow")
            return
        try:
            msg_id = int(parts[1])
        except ValueError:
            self._emit_serial_log("err", f"Invalid CHAT_SEND id: {line}", level="error", protocol="chat_flow")
            return
        gb_hex = parts[2].strip()
        user_text = decode_gb_hex(gb_hex)
        self._emit_serial_log("sys", f"CHAT_SEND received #{msg_id}: {user_text}", protocol="chat_flow")
        self.state.update(chat_status=self._build_chat_status(last_user_text=user_text))
        self._emit_status()
        threading.Thread(target=self._run_chat_send, args=(msg_id, user_text), daemon=True).start()

    def _run_chat_send(self, msg_id: int, user_text: str) -> None:
        result = self.chat_agent.generate_reply(user_text)
        if result["ok"]:
            self.send_command(f"CHAT_REPLY_BEGIN {msg_id}")
            for seq, chunk in enumerate(result["hex_chunks"]):
                self.send_command(f"CHAT_REPLY_CHUNK {msg_id} {seq} {chunk}")
            self.send_command(f"CHAT_REPLY_END {msg_id}")
            self._emit_serial_log("sys", f"CHAT_REPLY queued #{msg_id}: {len(result['hex_chunks'])} chunks", protocol="chat_flow")
            self.state.update(chat_status=self._build_chat_status(last_user_text=user_text, last_reply_text=result["text"]))
        else:
            error_text = result["error"] or "Chat reply failed."
            error_hex = encode_gb_hex(error_text[:20]) or "3F"
            self.send_command(f"CHAT_REPLY_BEGIN {msg_id}")
            self.send_command(f"CHAT_REPLY_CHUNK {msg_id} 0 {error_hex}")
            self.send_command(f"CHAT_REPLY_END {msg_id}")
            self._emit_serial_log("err", error_text, level="error", protocol="chat_flow")
            self.state.update(last_error=error_text, chat_status=self._build_chat_status(last_user_text=user_text, last_error=error_text))
        self._emit_status()

    def _handle_chat_context_item(self, line: str) -> None:
        parts = line.split(maxsplit=3)
        if len(parts) < 4:
            self._emit_serial_log("err", f"Malformed CHAT_CONTEXT_ITEM: {line}", level="error", protocol="chat_context")
            return
        try:
            idx = int(parts[1])
        except ValueError:
            self._emit_serial_log("err", f"Invalid CHAT_CONTEXT_ITEM index: {line}", level="error", protocol="chat_context")
            return
        role = parts[2]
        gb_hex = parts[3]
        self._ctx_items.append((idx, role, gb_hex))

    def _handle_chat_context_end(self) -> None:
        messages = self.chat_agent.reconstruct_from_context(self._ctx_items)
        self.chat_agent.set_history(messages)
        self.state.update(chat_status=self._build_chat_status())
        self._emit_serial_log("sys", f"Chat context rebuilt: {len(messages)} messages", protocol="chat_context")
        self._emit_status()
