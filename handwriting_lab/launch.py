"""后台启动本机识别服务，并打开同一房间的书写页面。"""
from pathlib import Path
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"


def status(port):
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{port}/api/status")
        # Local startup checks must not be redirected through the user's proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=10) as response:
            result = json.load(response)
        return result if result.get("app") == "handwriting_lab" else None
    except Exception:
        return None


def occupied(port):
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def show_ready(port, data, open_browser):
    url = data.get("urls", {}).get("local") or f"http://127.0.0.1:{port}/?room={data['room_id']}"
    print(f"\n手写识别演示已就绪：{url}")
    print("平板连接同一热点后，打开网页中的“平板连接”扫码访问。")
    print("关闭浏览器不会停止服务；请使用“停止手写识别演示.cmd”关闭。")
    if open_browser:
        webbrowser.open(url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("端口应在 1024～65535 之间。")
    existing = status(args.port)
    if existing:
        show_ready(args.port, existing, not args.no_browser)
        return
    if occupied(args.port):
        raise SystemExit(f"端口 {args.port} 已被其他程序占用。请关闭占用程序，或使用 --port 8001。")
    record_path = RUNTIME / "service.json"
    if record_path.exists():
        try:
            previous = json.loads(record_path.read_text(encoding="utf8"))
            previous_port = int(previous["port"])
            if (previous_port != args.port and previous.get("root") == str(ROOT)
                    and status(previous_port)):
                raise SystemExit(f"本项目已在端口 {previous_port} 运行。请先停止现有服务，再更换端口。")
        except (ValueError, KeyError, OSError):
            pass
    python = ROOT / ".venv/Scripts/python.exe"
    if not python.exists():
        raise SystemExit("缺少独立环境，请先运行 bootstrap.py。")
    RUNTIME.mkdir(parents=True, exist_ok=True)
    for directory in (RUNTIME / ".ultralytics", RUNTIME / ".matplotlib"):
        directory.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", YOLO_OFFLINE="true",
               HANDWRITING_PORT=str(args.port), YOLO_CONFIG_DIR=str(RUNTIME / ".ultralytics"),
               MPLCONFIGDIR=str(RUNTIME / ".matplotlib"), OMP_NUM_THREADS="4")
    with (RUNTIME / "server.log").open("ab") as log:
        process = subprocess.Popen(
            [str(python), "-m", "uvicorn", "backend:app", "--host", "0.0.0.0",
             "--port", str(args.port), "--workers", "1"],
            cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    import psutil
    record = {"pid": process.pid, "created_at": psutil.Process(process.pid).create_time(),
              "port": args.port, "app": "handwriting_lab", "root": str(ROOT)}
    (RUNTIME / "service.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf8")
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit("服务启动失败，详情请查看 handwriting_lab/runtime/server.log。")
        ready = status(args.port)
        if ready:
            show_ready(args.port, ready, not args.no_browser)
            return
        time.sleep(0.4)
    raise SystemExit("启动超过90秒。请查看 handwriting_lab/runtime/server.log，服务进程可能仍在准备中。")


if __name__ == "__main__":
    main()
