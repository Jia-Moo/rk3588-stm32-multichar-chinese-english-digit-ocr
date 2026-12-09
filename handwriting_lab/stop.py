"""只关闭由本项目启动且身份核对通过的后台服务。"""
from pathlib import Path
import json
import psutil

ROOT = Path(__file__).resolve().parent
RECORD = ROOT / "runtime/service.json"


def main():
    if not RECORD.exists():
        print("本项目没有记录正在运行的服务。")
        return
    data = json.loads(RECORD.read_text(encoding="utf8"))
    try:
        process = psutil.Process(int(data["pid"]))
        command = process.cmdline()
        valid = (data.get("app") == "handwriting_lab"
                 and abs(process.create_time() - data["created_at"]) < 0.1
                 and Path(process.cwd()).resolve() == ROOT
                 and "uvicorn" in command and "backend:app" in command)
        if not valid:
            raise SystemExit("进程身份核对不一致，未关闭任何程序。")
        # Windows虚拟环境的python.exe是启动器，实际服务在其子进程中。
        # 只关闭命令和工作目录都匹配的服务进程，避免仅关闭启动器留下端口。
        descendants = process.children(recursive=True)
        targets = []
        for child in descendants:
            # CREATE_NO_WINDOW仍可能由Windows附带conhost。它由系统回收，
            # 不把控制台宿主当作应用进程，也不直接终止系统宿主。
            if child.name().lower() == "conhost.exe":
                continue
            child_command = child.cmdline()
            if (Path(child.cwd()).resolve() != ROOT or "uvicorn" not in child_command
                    or "backend:app" not in child_command):
                raise SystemExit("服务子进程身份核对不一致，未关闭任何程序。")
            targets.append(child)
        targets.reverse()
        targets.append(process)
        for target in targets:
            try:
                target.terminate()
                target.wait(timeout=8)
            except psutil.TimeoutExpired:
                target.kill()
                target.wait(timeout=3)
            except psutil.NoSuchProcess:
                pass
        print("手写识别服务已停止。")
    except psutil.NoSuchProcess:
        print("服务已结束。")
    RECORD.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
