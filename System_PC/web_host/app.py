from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from serial_bridge import RUNTIME_DIR, SerialBridge


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


class ConnectionManager:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self.lock:
            self.clients.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self.lock:
            self.clients.discard(websocket)

    async def broadcast(self, payload: dict) -> None:
        stale: list[WebSocket] = []
        async with self.lock:
            for client in self.clients:
                try:
                    await client.send_json(payload)
                except Exception:
                    stale.append(client)
            for client in stale:
                self.clients.discard(client)


manager = ConnectionManager()
loop_holder: dict[str, asyncio.AbstractEventLoop | None] = {"loop": None}


def emit_from_thread(payload: dict) -> None:
    loop = loop_holder["loop"]
    if loop is None:
        return
    asyncio.run_coroutine_threadsafe(manager.broadcast(payload), loop)


bridge = SerialBridge(emit_from_thread)


@asynccontextmanager
async def lifespan(_: FastAPI):
    loop_holder["loop"] = asyncio.get_running_loop()
    try:
        yield
    finally:
        bridge.close_serial()


app = FastAPI(title="Qt Replica Web Host Stage 3", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class SerialOpenRequest(BaseModel):
    port: str
    baudrate: int = 115200


class SerialWriteRequest(BaseModel):
    line: str


class ModelSelectRequest(BaseModel):
    name: str


class MultiModeRequest(BaseModel):
    enabled: bool


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def api_status():
    return bridge.get_status()


@app.get("/api/ports")
async def api_ports():
    return {"ports": bridge.list_ports()}


@app.post("/api/serial/open")
async def api_serial_open(payload: SerialOpenRequest):
    ok, message = bridge.open_serial(payload.port, payload.baudrate)
    if not ok:
        raise HTTPException(status_code=400, detail=message)
    return {"ok": True, "message": message, "status": bridge.get_status()}


@app.post("/api/serial/close")
async def api_serial_close():
    bridge.close_serial()
    return {"ok": True, "status": bridge.get_status()}


@app.post("/api/serial/write")
async def api_serial_write(payload: SerialWriteRequest):
    ok, message = bridge.send_command(payload.line)
    if not ok:
        raise HTTPException(status_code=400, detail=message)
    return {"ok": True, "message": message}


@app.post("/api/model/select")
async def api_model_select(payload: ModelSelectRequest):
    try:
        status = bridge.select_model(payload.name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "status": status}


@app.post("/api/model/multi-mode")
async def api_model_multi_mode(payload: MultiModeRequest):
    return {"ok": True, "status": bridge.set_multi_mode(payload.enabled)}


@app.get("/api/debug/{name}")
async def api_debug_image(name: str):
    path = RUNTIME_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Debug image not found.")
    return FileResponse(path)


@app.get("/api/debug/multi/{name}")
async def api_debug_multi_image(name: str):
    path = RUNTIME_DIR / "multi_debug" / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Multi debug image not found.")
    return FileResponse(path)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    await websocket.send_json(bridge.get_status())
    try:
        while True:
            message = await websocket.receive_text()
            if message.strip().lower() == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        await manager.disconnect(websocket)
    except Exception:
        await manager.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
