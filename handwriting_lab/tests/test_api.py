"""真实ASGI/WebSocket双端检查；推理用可控替身验证过期结果处理。"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch
import uuid

import anyio
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backend


def read_message(websocket, seconds=5):
    """给内存WebSocket加超时，服务端漏发消息时测试应失败而非永久阻塞。"""
    async def receive():
        with anyio.fail_after(seconds):
            message = await websocket._send_rx.receive()
        websocket._raise_on_close(message)
        return json.loads(message["text"])
    return websocket.portal.call(receive)


def read_state(websocket, predicate=lambda state: True):
    for _ in range(50):
        message = read_message(websocket)
        if message.get("type") == "state" and predicate(message["state"]):
            return message["state"]
    raise AssertionError("未收到预期画板状态")


def draw_line(websocket):
    websocket.send_json({"type": "begin", "point": {"x": .5, "y": .15}})
    read_state(websocket, lambda state: state["active"] is not None)
    websocket.send_json({"type": "points", "points": [{"x": .5, "y": .5}]})
    read_state(websocket, lambda state: state["active"] is not None and len(state["active"]["points"]) == 2)
    websocket.send_json({"type": "end", "point": {"x": .5, "y": .85}})
    return read_state(websocket, lambda state: state["active"] is None and len(state["strokes"]) == 1)


def request_for(state, **overrides):
    return {"room_id": state["room_id"], "revision": state["revision"],
            "mode": state["mode"], "model": state["model"],
            "strokes": state["strokes"], "compare": False, **overrides}


def fake_result(*args):
    return [{"model_id": "knn", "model_name": "KNN", "text": "1",
             "candidates": [{"char": "1", "score": 1.0, "votes": 3}], "time_ms": .1}]


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client_context = TestClient(backend.app)
        self.client = self.client_context.__enter__()
        self.room_id = "test_" + uuid.uuid4().hex[:12]

    def tearDown(self):
        self.client_context.__exit__(None, None, None)

    def connection(self, client_id="writer0001", room_id=None):
        return self.client.websocket_connect(f"/ws/{room_id or self.room_id}?client_id={client_id}")

    def test_service_metadata_models_and_local_qr(self):
        self.assertEqual(self.client.get("/api/health").json()["app"], "handwriting_lab")
        models = self.client.get("/api/models").json()["models"]
        self.assertEqual(len(models), 14)
        self.assertEqual({item["id"] for item in models if "multi" in item["modes"]},
                         {"yolo_resnet18", "yolo_vit", "yolo_swin", "yolo_strokeformer", "yolo_traj_only"})
        self.assertTrue(all(item["available"] for item in models))
        qr = self.client.get("/api/qr", params={"url": f"http://127.0.0.1:8000/?room={self.room_id}"})
        self.assertEqual(qr.status_code, 200)
        self.assertTrue(qr.content.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(self.client.get("/api/qr", params={"url": "https://example.com"}).status_code, 400)

    def test_two_clients_sync_pen_strokes_undo_clear_and_configuration(self):
        with self.connection() as writer:
            initial = read_state(writer)
            self.assertEqual(initial["revision"], 0)
            with self.connection("display0001") as display:
                read_state(display, lambda state: state["clients"] == 2)
                writer.send_json({"type": "begin", "point": {"x": .25, "y": .25}})
                active = read_state(display, lambda state: state["active"] is not None)
                self.assertEqual(active["active"]["owner"], "writer0001")
                display.send_json({"type": "begin", "point": {"x": .8, "y": .8}})
                error = read_message(display)
                self.assertEqual(error["type"], "error")
                self.assertIn("另一台", error["message"])
                writer.send_json({"type": "end", "point": {"x": .75, "y": .75}})
                committed = read_state(display, lambda state: len(state["strokes"]) == 1 and state["active"] is None)
                self.assertEqual(len(committed["strokes"][0]), 2)
                writer.send_json({"type": "undo"})
                undone = read_state(display, lambda state: state["revision"] > committed["revision"])
                self.assertEqual(undone["strokes"], [])
                writer.send_json({"type": "clear"})
                cleared = read_state(display, lambda state: state["revision"] > undone["revision"])
                self.assertIsNone(cleared["result"])
                writer.send_json({"type": "config", "mode": "hanzi", "model": "strokeformer"})
                configured = read_state(display, lambda state: state["mode"] == "hanzi")
                self.assertEqual(configured["model"], "strokeformer")
                self.assertEqual(configured["strokes"], [])

    def test_reconnect_recovers_committed_and_disconnected_active_stroke(self):
        with self.connection() as writer:
            read_state(writer)
            writer.send_json({"type": "begin", "point": {"x": .2, "y": .2}})
            read_state(writer, lambda state: state["active"] is not None)
            writer.send_json({"type": "points", "points": [{"x": .7, "y": .7}]})
            read_state(writer, lambda state: len(state["active"]["points"]) == 2)
        with self.connection("reconnected0001") as recovered:
            state = read_state(recovered)
            self.assertIsNone(state["active"])
            self.assertEqual(len(state["strokes"]), 1)
            self.assertEqual(len(state["strokes"][0]), 2)

    def test_back_to_back_strokes_acknowledged_only_to_writer(self):
        with self.connection() as writer, self.connection("display0001") as display:
            read_state(writer, lambda state: state["clients"] == 2)
            read_state(display)
            for sequence in range(1, 4):
                x = sequence / 4
                writer.send_json({"type": "begin", "point": {"x": x, "y": .2}})
                writer.send_json({"type": "points", "points": [{"x": x, "y": .5}]})
                writer.send_json({"type": "end", "stroke_sequence": sequence})

            for sequence in range(1, 4):
                messages = [read_message(writer) for _ in range(3)]
                committed = messages[-1]
                self.assertEqual(committed["stroke_ack"], sequence)
                self.assertIsNone(committed["state"]["active"])
                self.assertEqual(len(committed["state"]["strokes"]), sequence)
                self.assertEqual(len(committed["state"]["strokes"][-1]), 2)
                display_updates = [read_message(display) for _ in range(3)]
                self.assertTrue(all("stroke_ack" not in update for update in display_updates))
                self.assertEqual(committed["state"], display_updates[-1]["state"])

    def test_rooms_do_not_share_input(self):
        with self.connection() as first:
            read_state(first)
            draw_line(first)
            with self.connection("other0001", "other_" + uuid.uuid4().hex[:12]) as second:
                state = read_state(second)
                self.assertEqual(state["strokes"], [])
                self.assertEqual(state["revision"], 0)

    def test_invalid_point_does_not_change_state(self):
        with self.connection() as writer:
            state = read_state(writer)
            writer.send_json({"type": "begin", "point": {"x": -1, "y": .2}})
            self.assertEqual(read_message(writer)["type"], "error")
            snapshot = backend.store.get(self.room_id).snapshot()
            self.assertEqual(snapshot["revision"], state["revision"])
            self.assertIsNone(snapshot["active"])

    def test_recognition_of_unsynced_or_stale_input_is_rejected(self):
        with self.connection() as writer:
            read_state(writer)
            state = draw_line(writer)
            response = self.client.post("/api/recognize", json=request_for(state, revision=state["revision"] - 1))
            self.assertEqual(response.status_code, 409)
            response = self.client.post("/api/recognize", json=request_for(state, strokes=[[{"x": .1, "y": .1}]]))
            self.assertEqual(response.status_code, 409)

    def test_background_result_is_broadcast_to_both_clients(self):
        with self.connection() as writer, self.connection("display0001") as display:
            read_state(writer)
            read_state(display)
            state = draw_line(writer)
            with patch.object(backend.engine, "recognize", side_effect=fake_result):
                response = self.client.post("/api/recognize", json=request_for(state))
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.json()["accepted"])
                first = read_state(writer, lambda current: current["result"] is not None)
                second = read_state(display, lambda current: current["result"] is not None)
                self.assertEqual(first["result"], second["result"])
                self.assertEqual(first["result"]["revision"], state["revision"])
                self.assertEqual(first["result"]["results"][0]["text"], "1")
                self.assertFalse(first["busy"])

    def test_multi_detector_switch_keeps_ink_and_uses_the_selected_detector(self):
        with self.connection() as writer:
            read_state(writer)
            writer.send_json({"type": "config", "mode": "multi", "model": "yolo_traj_only"})
            dense = read_state(writer, lambda state: state["mode"] == "multi")
            self.assertEqual(dense["detector"], "yolo_dense")
            drawn = draw_line(writer)
            writer.send_json({"type": "config", "mode": "multi", "model": drawn["model"], "detector": "yolo"})
            old = read_state(writer, lambda state: state["detector"] == "yolo")
            self.assertEqual(old["strokes"], drawn["strokes"])
            self.assertEqual(old["model"], drawn["model"])
            stale = self.client.post("/api/recognize", json=request_for(old, detector="yolo_dense"))
            self.assertEqual(stale.status_code, 409)
            with patch.object(backend.engine, "recognize", side_effect=fake_result) as infer:
                self.assertEqual(self.client.post("/api/recognize", json=request_for(old, detector="yolo")).status_code, 200)
                read_state(writer, lambda state: state["result"] is not None)
                infer.assert_called_once_with("multi", "yolo_traj_only", old["strokes"], False, "yolo")

    def test_late_result_after_new_input_is_discarded(self):
        started, release, completed = threading.Event(), threading.Event(), threading.Event()
        def slow(*args):
            started.set()
            try:
                if not release.wait(5):
                    raise RuntimeError("测试等待超时")
                return fake_result()
            finally:
                completed.set()
        try:
            with self.connection() as writer:
                read_state(writer)
                state = draw_line(writer)
                with patch.object(backend.engine, "recognize", side_effect=slow):
                    self.assertEqual(self.client.post("/api/recognize", json=request_for(state)).status_code, 200)
                    self.assertTrue(started.wait(3))
                    writer.send_json({"type": "clear"})
                    cleared = read_state(writer, lambda current: current["revision"] > state["revision"])
                    self.assertIsNone(cleared["result"])
                    self.assertFalse(cleared["busy"])
                    release.set()
                    self.assertTrue(completed.wait(3))
                    # 让ASGI循环消费后台任务的完成回调，再检查权威状态。
                    for _ in range(40):
                        self.client.get("/api/health")
                        if not backend.tasks:
                            break
                        time.sleep(.01)
                    snapshot = backend.store.get(self.room_id).snapshot()
                    self.assertIsNone(snapshot["result"])
                    self.assertFalse(snapshot["busy"])
                    self.assertEqual(snapshot["revision"], cleared["revision"])
        finally:
            release.set()


if __name__ == "__main__":
    unittest.main()
