"""DeepSeek-compatible chat agent for the Web host."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import requests


BASE_DIR = Path(__file__).resolve().parent


def _load_secret_config() -> tuple[str | None, str, str]:
    search_paths = [
        BASE_DIR.parent / "secret_config.py",
        BASE_DIR.parent.parent / "secret_config.py",
    ]
    for path in search_paths:
        if not path.exists():
            continue
        spec = importlib.util.spec_from_file_location("web_host_secret_config", path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return (
            getattr(module, "DEEPSEEK_API_KEY", None),
            getattr(module, "DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            getattr(module, "DEEPSEEK_MODEL", "deepseek-chat"),
        )
    return None, "https://api.deepseek.com", "deepseek-chat"


_CFG_KEY, _CFG_BASE_URL, _CFG_MODEL = _load_secret_config()


class ChatAgent:
    def __init__(self) -> None:
        self.api_key = os.environ.get("DEEPSEEK_API_KEY", _CFG_KEY)
        self.base_url = os.environ.get("DEEPSEEK_BASE_URL", _CFG_BASE_URL).rstrip("/")
        self.model = os.environ.get("DEEPSEEK_MODEL", _CFG_MODEL)
        self.system_prompt = (
            "你是一个中文助手。默认回答尽量简洁；"
            "当用户明确要求完整、全文、原文、全部时，再尽量完整输出。"
        )
        self.history: list[dict[str, str]] = [{"role": "system", "content": self.system_prompt}]

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def clear_history(self) -> None:
        self.history = [{"role": "system", "content": self.system_prompt}]

    def set_history(self, messages: list[dict[str, str]]) -> None:
        self.history = [{"role": "system", "content": self.system_prompt}]
        self.history.extend(messages)

    def decode_hex(self, gb_hex: str) -> str:
        if not gb_hex:
            return ""
        try:
            return bytes.fromhex(gb_hex).decode("gb2312", errors="replace")
        except Exception:
            return "?"

    def char_to_gb_hex(self, text: str) -> str:
        if not text:
            return ""
        try:
            return text.encode("gb2312", errors="replace").hex().upper()
        except Exception:
            return "3F"

    def text_to_gb_chunks(self, text: str, max_bytes: int = 28) -> list[str]:
        chunks: list[str] = []
        current = bytearray()
        for char in text:
            encoded = char.encode("gb2312", errors="replace")
            if current and len(current) + len(encoded) > max_bytes:
                chunks.append(bytes(current).hex().upper())
                current.clear()
            current.extend(encoded)
        if current:
            chunks.append(bytes(current).hex().upper())
        return chunks or ["3F"]

    def reconstruct_from_context(self, items: list[tuple[int, str, str]]) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        for idx, role, gb_hex in sorted(items, key=lambda item: item[0]):
            del idx
            messages.append(
                {
                    "role": "user" if role == "U" else "assistant",
                    "content": self.decode_hex(gb_hex),
                }
            )
        return messages

    def generate_reply(self, user_text: str) -> dict[str, Any]:
        if not self.api_key:
            return {
                "ok": False,
                "error": "DeepSeek API key is not configured. Set DEEPSEEK_API_KEY or System_PC/secret_config.py.",
                "text": "",
                "hex_chunks": [],
            }

        self.history.append({"role": "user", "content": user_text})
        request_messages = list(self.history)
        reply_parts: list[str] = []
        truncated = False
        try:
            for attempt in range(4):
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": request_messages,
                        "max_tokens": 1600,
                        "temperature": 0.7,
                    },
                    timeout=60,
                )
                if response.status_code != 200:
                    self.history.pop()
                    return {
                        "ok": False,
                        "error": f"DeepSeek API error: {response.status_code} {response.text[:120]}",
                        "text": "",
                        "hex_chunks": [],
                    }
                payload = response.json()
                choice = payload["choices"][0]
                part = choice["message"]["content"]
                reply_parts.append(part)
                finish_reason = choice.get("finish_reason", "")
                if finish_reason != "length":
                    break
                if attempt == 3:
                    truncated = True
                    break
                request_messages.append({"role": "assistant", "content": part})
                request_messages.append({"role": "user", "content": "继续上文，从断开的地方继续，不要重复前文。"})
            full_reply = "".join(reply_parts)
            if truncated:
                full_reply += "\n\n[回复过长，已达到自动续写上限，后文省略。]"
            self.history.append({"role": "assistant", "content": full_reply})
            return {
                "ok": True,
                "error": "",
                "text": full_reply,
                "hex_chunks": self.text_to_gb_chunks(full_reply),
            }
        except Exception as exc:
            self.history.pop()
            return {
                "ok": False,
                "error": f"DeepSeek request failed: {exc}",
                "text": "",
                "hex_chunks": [],
            }

    def get_status(self) -> dict[str, str | bool]:
        return {
            "configured": self.is_configured,
            "model": self.model,
            "base_url": self.base_url,
        }
