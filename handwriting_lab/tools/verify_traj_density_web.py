"""对通过冻结评估的 TrajOnly 做网页验收，然后原子发布候选。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import psutil
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.fixtures import MULTI, line
from tests.test_api import read_message, read_state, request_for


def wait_for_training(run, pid):
    if pid is None:
        return
    worker = psutil.Process(pid) if psutil.pid_exists(pid) else None
    while worker is not None and worker.is_running():
        time.sleep(30)
    path = run / "status.json"
    stage = json.loads(path.read_text(encoding="utf-8"))["stage"] if path.exists() else "未记录"
    print(f"训练进程已结束，阶段为 {stage}。", flush=True)
    if stage != "ready_for_web_check":
        raise SystemExit("训练未达到发布条件，保留原网页模型。")


def submit(client, mode, model_id, strokes, compare=False):
    room_id = uuid4().hex
    with client.websocket_connect(f"/ws/{room_id}?client_id=release-check") as ws:
        read_state(ws)
        ws.send_json({"type": "config", "mode": mode, "model": model_id})
        read_state(ws, lambda state: state["model"] == model_id)
        for index, stroke in enumerate(strokes, 1):
            ws.send_json({"type": "begin", "point": stroke[0]})
            read_state(ws, lambda state: state["active"] is not None)
            if len(stroke) > 1:
                ws.send_json({"type": "points", "points": stroke[1:]})
                read_state(ws, lambda state: len(state["active"]["points"]) == len(stroke))
            ws.send_json({"type": "end"})
            state = read_state(ws, lambda state: len(state["strokes"]) == index and not state["active"])
        client.post("/api/recognize", json=request_for(state, compare=compare)).raise_for_status()
        # Large CPU models may take time on their first load.
        for _ in range(20):
            message = read_message(ws, seconds=90)
            if message["type"] == "state" and message["state"]["result"] is not None:
                return message["state"]["result"]["results"]
        raise RuntimeError("网页没有返回验收结果。")


def verify(path):
    import backend
    from engine import ModelEngine
    from preprocessing import limit_traj_only_points, trajectory_features

    with patch.dict(os.environ, {"TRAJ_ONLY_DENSITY_CHECKPOINT": str(path.resolve())}):
        candidate_engine = ModelEngine()
    new = candidate_engine._load("traj_only")
    with (patch.object(backend, "engine", candidate_engine), TestClient(backend.app) as client,
          patch.object(new, "predict_with_traj", wraps=new.predict_with_traj) as calls):
        for n in (1, 768):
            points = [line(.2, .4, .8, .4, n)] if n > 1 else [[{"x": .5, "y": .5}]]
            result = submit(client, "hanzi", "traj_only", points)[0]
            actual = int(calls.call_args.args[2].sum())
            assert result["candidates"] and actual == n, (n, actual, result.get("error"))
        over = submit(client, "hanzi", "traj_only", [line(.2, .4, .8, .4, 769)])[0]
        assert over.get("point_counts") == {"collected": 769, "used": 768}, over
        assert over["candidates"] and calls.call_count == 3 and int(calls.call_args.args[2].sum()) == 768
        result = submit(client, "multi", "yolo_traj_only", MULTI, compare=True)
        assert len(result) == 5 and all("error" not in item for item in result), result
        traj = next(item for item in result if item["model_id"] == "yolo_traj_only")
        assert any(item["candidates"] for item in traj["items"]) and calls.call_count > 3, traj
        assert all(0 < int(call.args[2].sum()) <= 768 for call in calls.call_args_list[3:])

    with patch.dict(os.environ, {"TRAJ_ONLY_DENSITY_CHECKPOINT": "legacy"}):
        legacy = ModelEngine()._load("traj_only")
    latency = {}
    for count in (61, 768):
        for name, model, shrink in (("old_raw", legacy, False), ("old_guarded", legacy, True), ("new", new, False)):
            raw = [line(.2, .4, .8, .4, count)]
            times = []
            for _ in range(13):
                started = time.perf_counter()
                features, mask, length = trajectory_features(raw)
                if shrink:
                    features, mask = limit_traj_only_points(features, mask, length)
                model.predict_with_traj(None, features, mask)
                times.append((time.perf_counter() - started) * 1000)
            latency[f"{name}_{count}"] = {"p50_ms": round(float(np.median(times[1:])), 1),
                                          "p95_ms": round(float(np.percentile(times[1:], 95)), 1)}
    return latency


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--wait-pid", type=int)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    wait_for_training(args.run, args.wait_pid)
    report = json.loads((args.run / "final_report.json").read_text(encoding="utf-8"))
    if report.get("passed") is not True:
        raise SystemExit("冻结评估未通过，保留原网页模型。")
    candidate = args.run / f"traj_only_density_{args.version}.pth"
    latency = verify(candidate)
    verification = {"passed": True, "sha256": digest(candidate), "cpu_latency": latency}
    print(json.dumps(verification, ensure_ascii=False), flush=True)
    temp = args.run / "web_check.tmp"
    temp.write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(args.run / "web_check.json")
    if args.publish:
        release = ROOT / "models" / candidate.name
        if args.version == "v2" and digest(ROOT / "models/traj_only_density_v1.pth") != report.get("source_sha256"):
            raise SystemExit("网页 v1 权重与独立验收的基线不一致，暂停发布。")
        if release.exists():
            if digest(release) != verification["sha256"]:
                raise SystemExit("网页已存在不同的密度版权重，保留已发布文件。")
        else:
            pending = release.with_suffix(".tmp")
            shutil.copyfile(candidate, pending)
            if digest(pending) != verification["sha256"]:
                raise RuntimeError("发布副本与已验收的候选权重不一致。")
            pending.replace(release)
        print(f"已发布 {release}。", flush=True)


if __name__ == "__main__":
    main()
