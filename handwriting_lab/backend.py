"""本地网页服务：画板状态同步与顺序后台推理。"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from copy import deepcopy
import io
import os
from pathlib import Path
import re
import secrets
import time

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine import ModelEngine
from network_info import network_payload
from preprocessing import validate_strokes
from rooms import RoomStore
import traj_study

BASE = Path(__file__).resolve().parent
APP_VERSION = "1.0.0"
engine = ModelEngine()
store = RoomStore()
tasks = set()
pool = None


async def expire_strokes():
    while True:
        await asyncio.sleep(5)
        for room in list(store.rooms.values()):
            if room.active and time.monotonic() - room.last_active > 30:
                room.strokes.append(room.active["points"])
                room.active = None
                room.changed()
                await store.broadcast(room)


@asynccontextmanager
async def lifespan(app):
    global pool
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="handwriting-inference")
    watchdog = asyncio.create_task(expire_strokes())
    yield
    watchdog.cancel()
    for task in list(tasks):
        task.cancel()
    await asyncio.gather(watchdog, *tasks, return_exceptions=True)
    pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="手写识别演示台", version=APP_VERSION, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")


@app.get("/")
async def index():
    return FileResponse(BASE / "static/index.html", headers={"Cache-Control": "no-store"})


def get_room(room_id):
    try:
        return store.get(room_id or store.default_room)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.get("/api/health")
async def health():
    return {"app": "handwriting_lab", "ok": True, "version": APP_VERSION}


@app.get("/api/status")
async def status():
    port = int(os.environ.get("HANDWRITING_PORT", "8000"))
    room = store.get(store.default_room)
    network = await asyncio.to_thread(network_payload, room.room_id, port)
    local = network["local_url"]
    write = network["addresses"][0]["url"] if network["addresses"] else local
    return {"app": "handwriting_lab", "version": APP_VERSION, "room_id": room.room_id, "port": port,
            "models": engine.registry(), "network": network["addresses"],
            "urls": {"local": local, "write": write, "display": local + "&view=display"}}


@app.get("/api/models")
async def models():
    return {"models": engine.registry()}


@app.get("/api/network")
async def network(room_id: str | None = None):
    room = get_room(room_id)
    return await asyncio.to_thread(network_payload, room.room_id, int(os.environ.get("HANDWRITING_PORT", "8000")))


@app.get("/api/qr")
async def qr(url: str = Query(max_length=512)):
    if not re.match(r"^http://(?:\d{1,3}\.){3}\d{1,3}:\d{1,5}/\?room=[A-Za-z0-9_-]{4,64}(?:&view=display)?$", url):
        raise HTTPException(400, "请使用本页提供的本机或局域网链接。")
    import qrcode
    image = qrcode.make(url, border=2, box_size=6)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return Response(output.getvalue(), media_type="image/png")


class RecognizeRequest(BaseModel):
    room_id: str = Field(min_length=4, max_length=64)
    revision: int = Field(ge=0)
    mode: str
    model: str
    detector: str | None = None
    compare: bool = False
    strokes: list[list[dict]] = Field(max_length=256)


class TrajSampleRequest(BaseModel):
    room_id: str = Field(min_length=4, max_length=64)
    revision: int = Field(ge=0)
    index: int = Field(ge=0)


@app.get("/api/traj-study")
async def traj_study_progress(room_id: str):
    room = get_room(room_id)
    return traj_study.progress(traj_study.read_samples(room.room_id))


@app.post("/api/traj-study")
async def traj_study_capture(payload: TrajSampleRequest):
    room = get_room(payload.room_id)
    if room.active or room.revision != payload.revision or not room.strokes:
        raise HTTPException(409, "请写完当前汉字，等待笔迹同步后再提交。")
    status, saved = traj_study.save_sample(room.room_id, payload.index, room.strokes)
    if saved:
        room.strokes = []
        room.changed()
        await store.broadcast(room)
    return status


@app.get("/api/traj-study/results")
async def traj_study_results(room_id: str):
    room = get_room(room_id)
    samples = traj_study.read_samples(room.room_id)
    if not samples:
        raise HTTPException(400, "请先提交至少一个手写样本。")
    return await asyncio.get_running_loop().run_in_executor(pool, traj_study.evaluate, engine, samples)


async def run_inference(room, request_id, revision, mode, model, strokes, compare, detector):
    try:
        results = await asyncio.get_running_loop().run_in_executor(pool, engine.recognize, mode, model, strokes, compare, detector)
        if room.request_id != request_id or room.revision != revision:
            return
        room.result = {"revision": revision, "mode": mode, "compare": compare, "results": results}
    except asyncio.CancelledError:
        raise
    except Exception as error:
        if room.request_id != request_id or room.revision != revision:
            return
        room.result = {"revision": revision, "mode": mode, "compare": compare,
                       "results": [{"model_id": model, "model_name": model, "text": "", "candidates": [], "error": str(error)}]}
    finally:
        if room.request_id == request_id:
            room.busy = False
            room.request_id = None
            await store.broadcast(room)


@app.post("/api/recognize")
async def recognize(payload: RecognizeRequest):
    room = get_room(payload.room_id)
    if room.active:
        raise HTTPException(409, "请先抬笔，等待笔画同步完成。")
    if room.revision != payload.revision or room.mode != payload.mode or room.model != payload.model:
        raise HTTPException(409, "画板已更新，请使用最新笔迹识别。")
    if room.mode == "multi" and payload.detector is not None and room.detector != payload.detector:
        raise HTTPException(409, "YOLO 检测器正在同步，请稍后重试。")
    if room.busy:
        raise HTTPException(409, "正在识别，请稍候。")
    try:
        strokes = validate_strokes(payload.strokes)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    if not strokes:
        raise HTTPException(400, "请先在画板上书写。")
    if strokes != room.strokes:
        raise HTTPException(409, "笔迹尚未同步完成，请稍后重试。")
    request_id = secrets.token_hex(8)
    room.request_id, room.busy, room.result = request_id, True, None
    revision, mode, model, detector = room.revision, room.mode, room.model, room.detector
    snapshot = deepcopy(strokes)
    await store.broadcast(room)
    task = asyncio.create_task(run_inference(room, request_id, revision, mode, model, snapshot, payload.compare, detector))
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return {"accepted": True, "request_id": request_id}


@app.websocket("/ws/{room_id}")
async def websocket_endpoint(websocket: WebSocket, room_id: str, client_id: str = ""):
    try:
        room = store.get(room_id)
        if not re.fullmatch(r"[A-Za-z0-9_-]{4,80}", client_id):
            raise ValueError("连接编号无效。")
    except ValueError:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    if client_id in room.connections.values():
        await websocket.send_json({"type": "error", "message": "此书写连接已打开，请刷新页面建立新连接。"})
        await websocket.close(code=1008)
        return
    room.connections[websocket] = client_id
    await store.broadcast(room)
    try:
        while True:
            message = await websocket.receive_json()
            try:
                if not isinstance(message, dict):
                    raise ValueError("画板操作格式错误。")
                if message.get("type") == "sync":
                    await store.broadcast(room)
                    continue
                changed = room.edit(client_id, message)
                sequence = message.get("stroke_sequence")
                acknowledge = message.get("type") == "end" and type(sequence) is int and sequence > 0
                if acknowledge:
                    room.stroke_acks[client_id] = sequence
                if changed or acknowledge:
                    await store.broadcast(room)
            except (ValueError, TypeError, KeyError) as error:
                await websocket.send_json({"type": "error", "message": str(error)})
    except (WebSocketDisconnect, RuntimeError, ValueError):
        pass
    finally:
        await store.disconnect(room, websocket)
