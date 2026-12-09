"""校验已安装的推理资产的大小与 SHA-256。"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rk3588", action="store_true", help="同时校验 RK3588 加速模型")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "source_manifest.json").read_text(encoding="utf-8"))
    files = manifest["common"] + (manifest["rk3588"] if args.rk3588 else [])
    errors = []
    for item in files:
        path = ROOT / item["destination"]
        if not path.is_file() or path.stat().st_size != item["size"]:
            errors.append(item["destination"])
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                errors.append(item["destination"])
    if errors:
        raise SystemExit("缺少资产或校验失败：\n" + "\n".join(errors))
    print(f"SHA-256 verified for {len(files)} assets.")


if __name__ == "__main__":
    main()
