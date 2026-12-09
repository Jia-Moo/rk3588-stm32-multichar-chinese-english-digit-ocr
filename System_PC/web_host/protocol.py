from __future__ import annotations

from typing import Any


CHAR_MAP = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def classify_line(line: str) -> dict[str, Any]:
    text = line.strip()
    protocol = "raw"
    level = "info"
    note = ""

    if text.startswith("OK HANZI_PENDING"):
        protocol = "ok_hanzi_pending"
    elif text.startswith("OK CHAT_IME"):
        protocol = "ok_chat_ime"
    elif text.startswith("OK "):
        protocol = "ok"
    elif text.startswith("ERROR "):
        protocol = "error"
        level = "error"
    elif text.startswith("RECOGNIZE "):
        protocol = "recognize_result"
    elif text.startswith("RESULT "):
        protocol = "result"
    elif text.startswith("IMAGE "):
        protocol = "image"
    elif text.startswith("SCORE "):
        protocol = "score"
    elif text.startswith("TEST_PROGRESS"):
        protocol = "test_progress"
    elif text.startswith("TEST_DETAIL"):
        protocol = "test_detail"
    elif text.startswith("TEST_RESULT"):
        protocol = "test_result"
    elif text.startswith("HANZI_RESULT"):
        protocol = "hanzi_result"
    elif text.startswith("HANZI_MULTI_RESULT"):
        protocol = "hanzi_multi_result"
    elif text.startswith("CHAT_SEND "):
        protocol = "chat_send"
    elif text.startswith("CHAT_SESSION_NEW"):
        protocol = "chat_session_new"
    elif text.startswith("CHAT_CONTEXT_BEGIN"):
        protocol = "chat_context_begin"
    elif text.startswith("CHAT_CONTEXT_ITEM"):
        protocol = "chat_context_item"
    elif text.startswith("CHAT_CONTEXT_END"):
        protocol = "chat_context_end"
    elif text.startswith("CHAT_"):
        protocol = "chat"
        note = "Chat protocol recognized."
    elif text.startswith("TRAJ "):
        protocol = "traj_header"

    return {
        "line": text,
        "protocol": protocol,
        "level": level,
        "note": note,
    }


def parse_kv_pairs(data: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in data.split(","):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        result[key.strip()] = value.strip()
    return result


def parse_recognize_result(line: str) -> dict[str, Any] | None:
    if line.startswith("RECOGNIZE "):
        kv = parse_kv_pairs(line[10:])
    elif line.startswith("RESULT "):
        kv = parse_kv_pairs(line[7:])
    else:
        return None

    label = int(kv.get("label", kv.get("digit", "-1")))
    char = kv.get("char", "?")
    confidence = float(kv.get("conf", "0"))
    model = int(kv.get("model", "0"))
    time_us = int(kv.get("time_us", "0"))
    model_name = {0: "FNN", 1: "EMNIST", 2: "Hanzi"}.get(model, f"Model{model}")

    if char == "?" and 0 <= label < len(CHAR_MAP):
        char = CHAR_MAP[label]
    elif char == "?" and 0 <= label <= 9:
        char = str(label)

    return {
        "label": label,
        "char": char,
        "confidence": confidence,
        "model": model,
        "model_name": model_name,
        "time_us": time_us,
    }


def parse_image_payload(line: str) -> list[float]:
    if not line.startswith("IMAGE "):
        return []
    data = [float(value) for value in line[6:].split(",") if value]
    return data if len(data) == 784 else []


def parse_score_payload(line: str, num_classes: int) -> list[float]:
    scores = [0.0] * num_classes
    if not line.startswith("SCORE "):
        return scores

    for item in line[6:].split(","):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        idx = int(key)
        if 0 <= idx < num_classes:
            scores[idx] = float(value)
    return scores


def build_top_items(
    scores: list[float],
    max_items: int = 10,
    labels: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    indexed = list(enumerate(scores))
    indexed.sort(key=lambda item: item[1], reverse=True)
    top_items: list[dict[str, Any]] = []

    for idx, value in indexed[:max_items]:
        if labels and idx in labels:
            label = labels[idx]
        elif idx < len(CHAR_MAP):
            label = CHAR_MAP[idx]
        else:
            label = str(idx)

        top_items.append(
            {
                "index": idx,
                "label": label,
                "score": value,
                "percent": round(value * 100.0, 2),
            }
        )

    return top_items


def encode_gb_hex(text: str) -> str:
    try:
        return text.encode("gb2312", errors="replace").hex().upper()
    except Exception:
        return "3F"


def decode_gb_hex(gb_hex: str) -> str:
    try:
        return bytes.fromhex(gb_hex).decode("gb2312", errors="replace")
    except Exception:
        return "?"


def build_hanzi_result_line(model_name: str, candidates: list[dict[str, Any]]) -> str:
    parts = [f"HANZI_RESULT {model_name}"]
    for item in candidates[:5]:
        parts.append(f"{encode_gb_hex(item['char'])} {int(item['conf'] + 0.5)}")
    return " ".join(parts)


def build_hanzi_multi_result_line(model_name: str, results: list[dict[str, Any]]) -> str:
    parts = [f"HANZI_MULTI_RESULT {model_name} {len(results)}"]
    for item in results:
        parts.append(f"{encode_gb_hex(item['char'])} {int(item['conf'] + 0.5)}")
    return " ".join(parts)
