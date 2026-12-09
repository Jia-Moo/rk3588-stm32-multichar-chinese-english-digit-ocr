"""在当前副本内准备独立环境；不会访问或安装到原项目。"""
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv/Scripts/python.exe"


def main():
    if not PYTHON.exists():
        if sys.version_info[:2] != (3, 12):
            raise SystemExit("请使用 Python 3.12 运行 bootstrap.py。")
        print("正在建立本项目的独立 Python 环境…", flush=True)
        venv.EnvBuilder(with_pip=True).create(ROOT / ".venv")
    lock = ROOT / "requirements-lock.txt"
    requirements = lock if lock.exists() else ROOT / "requirements.txt"
    print("正在安装本地识别所需依赖，首次运行需要联网…", flush=True)
    subprocess.run([str(PYTHON), "-m", "pip", "install", "-r", str(requirements)], cwd=ROOT, check=True)
    print("环境准备完成。")


if __name__ == "__main__":
    main()
