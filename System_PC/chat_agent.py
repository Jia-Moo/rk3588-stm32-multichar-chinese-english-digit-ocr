"""
手写聊天 DeepSeek API 代理 + GB2312 分包
"""

import os, requests

# ---------- 从本地 secret_config.py 读取 API 配置 ----------
try:
    from secret_config import (          # pylint: disable=import-error
        DEEPSEEK_API_KEY,
        DEEPSEEK_BASE_URL,
        DEEPSEEK_MODEL,
    )
except ImportError:
    DEEPSEEK_API_KEY   = None
    DEEPSEEK_BASE_URL  = "https://api.deepseek.com"
    DEEPSEEK_MODEL     = "deepseek-chat"

# 环境变量是最高优先级覆盖 (CI / 部署场景)
_API_KEY  = os.environ.get("DEEPSEEK_API_KEY",  DEEPSEEK_API_KEY)
_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", DEEPSEEK_BASE_URL)
_MODEL    = os.environ.get("DEEPSEEK_MODEL",    DEEPSEEK_MODEL)


class ChatAgent:
    def __init__(self, api_key=None):
        self.api_key = api_key or _API_KEY
        self.base_url = _BASE_URL.rstrip("/")
        self.model = _MODEL
        self.history = [
            {"role": "system", "content": (
                '你是一个中文助手。默认回答尽量简短；'
                '但当用户明确要求"完整""全文""原文""全部"时，'
                '必须尽量完整输出，不要因为简短原则省略内容。'
            )}
        ]

    def _text_to_gb_chunks(self, text, max_bytes=28):
        """UTF-8文本 → GB2312 bytes → hex chunk列表, 按字符切分不切断多字节字符"""
        chunks = []
        cur = bytearray()
        for ch in text:
            b = ch.encode("gb2312", errors="replace")
            if len(cur) + len(b) > max_bytes:
                if cur:
                    chunks.append(bytes(cur).hex().upper())
                    cur.clear()
            cur.extend(b)
        if cur:
            chunks.append(bytes(cur).hex().upper())
        return chunks if chunks else ["3F"]

    def call_deepseek(self, user_text):
        """调用 DeepSeek API, 返回 GB2312 hex chunk 列表。
        如果 finish_reason=length 则自动续写, 最多续写 3 次。"""
        if not self.api_key:
            return self._text_to_gb_chunks("请先配置API密钥，请管理员配置")

        self.history.append({"role": "user", "content": user_text})

        full_reply = ""
        request_messages = list(self.history)
        truncated = False

        try:
            for k in range(4):  # 第0次=首请求, 最多续写3次
                resp = requests.post(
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

                if resp.status_code != 200:
                    self.history.pop()
                    return self._text_to_gb_chunks(f"API错误: {resp.status_code}")

                data = resp.json()
                choice = data["choices"][0]
                part = choice["message"]["content"]
                finish = choice.get("finish_reason", "?")

                full_reply += part

                print(f"[DeepSeek] part={k}, finish_reason={finish}, "
                      f"part_chars={len(part)}, total_chars={len(full_reply)}")

                if finish != "length":
                    break

                if k == 3:
                    truncated = True
                    break

                # 续写: 把已生成内容喂给模型, 让它继续
                request_messages.append({"role": "assistant", "content": part})
                request_messages.append({
                    "role": "user",
                    "content": "继续上文，从断开的地方继续，不要重复前文。"
                })

            if truncated:
                full_reply += "\n\n[回复过长，已达到续写上限，后文省略。]"

            self.history.append({"role": "assistant", "content": full_reply})
            return self._text_to_gb_chunks(full_reply)

        except Exception as e:
            self.history.pop()
            return self._text_to_gb_chunks(f"网络错误: {str(e)[:30]}")

    def clear_history(self):
        self.history = [self.history[0]]

    def set_history(self, messages):
        """Replace history with reconstructed context from TF card."""
        self.history = [self.history[0]]  # keep system prompt
        self.history.extend(messages)

    def reconstruct_from_context(self, items):
        """
        Reconstruct history from context items received from STM32.
        items: list of (idx, role_char, gb_hex) tuples
               e.g. [(0, 'U', 'C4E3BAC3'), (1, 'A', 'C4E3BAC3A3A1...'), ...]
        Returns list of {"role": "...", "content": "..."} dictionaries.
        """
        messages = []
        # Sort by idx to ensure correct order
        items_sorted = sorted(items, key=lambda x: x[0])
        for idx, role_char, gb_hex in items_sorted:
            if not gb_hex:
                continue
            try:
                text = bytes.fromhex(gb_hex).decode("gb2312", errors="replace")
            except Exception:
                text = "?"
            role = "user" if role_char == 'U' else "assistant"
            messages.append({"role": role, "content": text})
        return messages


# ==================== 测试 ====================

if __name__ == "__main__":
    agent = ChatAgent()
    print("ChatAgent test:")
    chunks = agent.call_deepseek("你好")
    for i, c in enumerate(chunks):
        print(f"  chunk {i}: {c} ({len(c)//2}B GB2312)")
