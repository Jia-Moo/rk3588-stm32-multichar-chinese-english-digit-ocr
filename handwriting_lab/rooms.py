"""演示房间的权威状态；未完成笔画由单一连接持有。"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field
import re
import secrets
import time

from preprocessing import validate_strokes
from engine import DEFAULT_YOLO_DETECTOR, MODEL_SPECS, YOLO_DETECTORS

DEFAULT_MODELS = {"digit": "knn", "character": "emnist", "hanzi": "swin", "multi": "yolo_swin"}
MODE_MODELS = {mode: {key for key, spec in MODEL_SPECS.items() if mode in spec["modes"]}
               for mode in DEFAULT_MODELS}


@dataclass
class Room:
    room_id: str
    revision: int = 0
    mode: str = "digit"
    model: str = "knn"
    detector: str = DEFAULT_YOLO_DETECTOR
    strokes: list = field(default_factory=list)
    active: dict | None = None
    result: dict | None = None
    busy: bool = False
    request_id: str | None = None
    connections: dict = field(default_factory=dict)
    stroke_acks: dict = field(default_factory=dict)
    last_active: float = field(default_factory=time.monotonic)
    broadcast_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def snapshot(self):
        return deepcopy({"room_id": self.room_id, "revision": self.revision, "mode": self.mode,
                         "model": self.model, "detector": self.detector, "strokes": self.strokes, "active": self.active,
                         "result": self.result, "busy": self.busy, "clients": len(self.connections)})

    def changed(self):
        self.revision += 1
        self.result = None
        self.busy = False
        self.request_id = None
        self.last_active = time.monotonic()

    def edit(self, client_id, message):
        action = message.get("type")
        if action == "ping":
            return False
        if self.active and self.active["owner"] != client_id:
            raise ValueError("另一台设备正在书写，请等待它抬笔。")
        if action == "begin":
            if self.active:
                raise ValueError("请先结束当前笔画。")
            if len(self.strokes) >= 256:
                raise ValueError("笔画已达到256笔，请清空或分段识别。")
            point = validate_strokes([[message.get("point")]])[0][0]
            if sum(map(len, self.strokes)) >= 20000:
                raise ValueError("点数已达到上限，请清空或分段识别。")
            self.active = {"owner": client_id, "points": [point]}
        elif action == "points":
            if not self.active:
                raise ValueError("笔画已经结束，请重新落笔。")
            raw = message.get("points")
            if not raw:
                return False
            points = validate_strokes([raw])[0]
            if sum(map(len, self.strokes)) + len(self.active["points"]) + len(points) > 20000:
                raise ValueError("点数已达到上限，请清空或分段识别。")
            self.active["points"].extend(points)
        elif action in ("end", "cancel"):
            if not self.active:
                return False
            if action == "end":
                if message.get("point") is not None:
                    point = validate_strokes([[message["point"]]])[0][0]
                    if sum(map(len, self.strokes)) + len(self.active["points"]) < 20000:
                        self.active["points"].append(point)
                self.strokes.append(self.active["points"])
            self.active = None
        elif action == "clear":
            self.strokes = []
            self.active = None
        elif action == "undo":
            if self.active:
                self.active = None
            elif self.strokes:
                self.strokes.pop()
            else:
                return False
        elif action == "config":
            mode = message.get("mode", self.mode)
            if mode not in DEFAULT_MODELS:
                raise ValueError("未知的识别模式。")
            model = message.get("model", DEFAULT_MODELS[mode])
            if model not in MODE_MODELS[mode]:
                raise ValueError("该模型不适用于当前识别模式。")
            detector = message.get("detector", self.detector)
            if "detector" in message and (mode != "multi" or not isinstance(detector, str) or detector not in YOLO_DETECTORS):
                raise ValueError("请在汉字多字模式选择有效的 YOLO 检测器。")
            if self.active:
                raise ValueError("请先抬笔再切换模型或模式。")
            # 多字画布与正方形画布几何不同，切换任务清空，避免拉伸旧笔迹。
            if mode != self.mode:
                self.strokes = []
            self.mode, self.model, self.detector = mode, model, detector
        else:
            raise ValueError("未知的画板操作。")
        self.changed()
        return True


class RoomStore:
    def __init__(self):
        self.default_room = secrets.token_hex(4)
        self.rooms = {self.default_room: Room(self.default_room)}

    def get(self, room_id):
        if not isinstance(room_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", room_id):
            raise ValueError("演示房间编号无效，请重新打开分享链接。")
        if room_id not in self.rooms:
            if len(self.rooms) >= 32:
                inactive = [room for room in self.rooms.values() if not room.connections and not room.busy and room.room_id != self.default_room]
                if not inactive:
                    raise ValueError("同时打开的演示房间过多。")
                oldest = min(inactive, key=lambda room: room.last_active)
                self.rooms.pop(oldest.room_id)
            self.rooms[room_id] = Room(room_id)
        return self.rooms[room_id]

    async def broadcast(self, room):
        async with room.broadcast_lock:
            payload = {"type": "state", "state": room.snapshot()}
            stroke_acks = room.stroke_acks.copy()
            for websocket, client_id in list(room.connections.items()):
                message = {**payload, "stroke_ack": stroke_acks[client_id]} if client_id in stroke_acks else payload
                try:
                    await asyncio.wait_for(websocket.send_json(message), timeout=2)
                except Exception:
                    room.connections.pop(websocket, None)
                    room.stroke_acks.pop(client_id, None)

    async def disconnect(self, room, websocket):
        client_id = room.connections.pop(websocket, None)
        room.stroke_acks.pop(client_id, None)
        if room.active and room.active["owner"] == client_id:
            if room.active["points"]:
                room.strokes.append(room.active["points"])
            room.active = None
            room.changed()
        await self.broadcast(room)
