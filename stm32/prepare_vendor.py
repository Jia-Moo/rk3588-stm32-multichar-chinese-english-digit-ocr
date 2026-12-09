"""Populate the STM32 libraries and board drivers from EmbedFire's example bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("examples", type=Path, help="Path to the 20240202 F103VE example directory")
    args = parser.parse_args()
    records = json.loads((HERE / "vendor-sources.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="ocr-stm32-") as tmp:
        staging = Path(tmp)
        for item in records:
            source = args.examples / item["source"]
            if not source.is_file():
                raise SystemExit(f"Missing vendor file: {item['source']}")
            data = source.read_bytes().replace(b"\r\n", b"\n")
            if digest(data) != item["sha256"]:
                raise SystemExit(f"Vendor file does not match the supported version: {item['source']}")
            path = staging / item["destination"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "apply", "--unidiff-zero", "--whitespace=nowarn", str(HERE / "vendor-changes.patch")],
            cwd=staging,
            check=True,
        )

        verified = {}
        for item in records:
            name = item["destination"]
            data = (staging / name).read_bytes()
            if digest(data) != item["prepared_sha256"]:
                raise SystemExit(f"Prepared file did not match the expected version: {name}")
            destination = PROJECT / name
            if destination.exists() and destination.read_bytes().replace(b"\r\n", b"\n") != data:
                raise SystemExit(f"Refusing to overwrite a locally modified file: {name}")
            verified[destination] = data

        for destination, data in verified.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
    print(f"Prepared {len(verified)} STM32 dependency files.")


if __name__ == "__main__":
    main()
