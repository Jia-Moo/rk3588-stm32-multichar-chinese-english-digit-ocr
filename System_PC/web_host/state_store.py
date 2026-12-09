from __future__ import annotations

import copy
import threading
import time
from typing import Any


class StateStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: dict[str, Any] = {
            "type": "status",
            "connected": False,
            "port": "",
            "baudrate": 115200,
            "ports": [],
            "last_error": "",
            "rx_lines": 0,
            "tx_lines": 0,
            "rx_bytes": 0,
            "tx_bytes": 0,
            "recognize_count": 0,
            "current_result": None,
            "current_image": None,
            "current_scores": [],
            "current_topk": [],
            "history": [],
            "hanzi_candidates": [],
            "hanzi_result": None,
            "multi_hanzi_result": None,
            "selected_model": "",
            "available_models": [],
            "multi_mode": False,
            "chat_status": {
                "configured": False,
                "model": "",
                "base_url": "",
                "history_count": 0,
                "last_user_text": "",
                "last_reply_text": "",
                "last_error": "",
            },
            "test_status": {
                "summary": "Not started",
                "details": [],
            },
            "updated_at": time.time(),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)

    def update(self, **changes: Any) -> dict[str, Any]:
        with self._lock:
            self._state.update(changes)
            self._state["updated_at"] = time.time()
            return self.snapshot()

    def mark_rx(self, size: int) -> dict[str, Any]:
        with self._lock:
            self._state["rx_bytes"] += size
            self._state["updated_at"] = time.time()
            return self.snapshot()

    def mark_tx(self, size: int) -> dict[str, Any]:
        with self._lock:
            self._state["tx_bytes"] += size
            self._state["updated_at"] = time.time()
            return self.snapshot()

    def count_line(self, direction: str) -> dict[str, Any]:
        with self._lock:
            if direction == "rx":
                self._state["rx_lines"] += 1
            elif direction == "tx":
                self._state["tx_lines"] += 1
            self._state["updated_at"] = time.time()
            return self.snapshot()

    def append_history(self, row: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._state["history"].append(row)
            self._state["history"] = self._state["history"][-50:]
            self._state["updated_at"] = time.time()
            return self.snapshot()

    def set_test_summary(self, summary: str) -> dict[str, Any]:
        with self._lock:
            self._state["test_status"]["summary"] = summary
            self._state["updated_at"] = time.time()
            return self.snapshot()

    def append_test_detail(self, detail: str) -> dict[str, Any]:
        with self._lock:
            self._state["test_status"]["details"].append(detail)
            self._state["test_status"]["details"] = self._state["test_status"]["details"][-200:]
            self._state["updated_at"] = time.time()
            return self.snapshot()
