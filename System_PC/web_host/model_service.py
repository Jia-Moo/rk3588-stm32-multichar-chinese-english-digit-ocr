from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

from image_pipeline import gaussian_soft_blur, render_strokes, save_hanzi_debug


BASE_DIR = Path(__file__).resolve().parent
SYSTEM_PC_DIR = BASE_DIR.parent
QT_HOST_DIR = SYSTEM_PC_DIR / "qt_host"

if str(QT_HOST_DIR) not in sys.path:
    sys.path.insert(0, str(QT_HOST_DIR))

from hanzi_model import HanziRecognizer, points_to_seq_features  # type: ignore  # noqa: E402


MODEL_SPECS = {
    "ResNet18": SYSTEM_PC_DIR / "model_data" / "hanzi_resnet18.pth",
    "ViT": SYSTEM_PC_DIR / "model_data" / "hanzi_vit.pth",
    "Swin": SYSTEM_PC_DIR / "model_data" / "hanzi_swin.pth",
    "StrokeFormer": SYSTEM_PC_DIR / "model_data" / "strokeformer.pth",
    "TrajOnly": SYSTEM_PC_DIR / "model_data" / "traj_only.pth",
}


class ModelService:
    def __init__(self, runtime_dir: Path) -> None:
        self.runtime_dir = runtime_dir
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.label_map_path = SYSTEM_PC_DIR / "olhwdb_processed" / "label_map.json"
        self.loaded: dict[str, HanziRecognizer] = {}
        self.available = [name for name, path in MODEL_SPECS.items() if path.exists()]
        self.selected = "Swin" if "Swin" in self.available else (self.available[0] if self.available else "")
        self.multi_pipeline = self._load_multi_pipeline()
        if self.selected:
            self.select(self.selected)

    def _load_multi_pipeline(self):
        pipeline_path = SYSTEM_PC_DIR / "multi_hanzi_pipeline.py"
        if not pipeline_path.exists():
            return None
        spec = importlib.util.spec_from_file_location("web_multi_hanzi_pipeline", pipeline_path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.MultiHanziPipeline(
            yolo_path=str(SYSTEM_PC_DIR / "model_data" / "yolo_hanzi.pt"),
            model_path=str(SYSTEM_PC_DIR / "model_data" / "hanzi_swin.pth"),
            label_map_path=str(self.label_map_path),
        )

    def select(self, name: str) -> dict[str, Any]:
        if name not in self.available:
            raise ValueError(f"Model '{name}' is not available.")
        if name not in self.loaded:
            recognizer = HanziRecognizer(str(MODEL_SPECS[name]), str(self.label_map_path) if self.label_map_path.exists() else None)
            if not recognizer.is_loaded():
                raise RuntimeError(f"Failed to load model '{name}'.")
            self.loaded[name] = recognizer
        self.selected = name
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "selected": self.selected,
            "available": list(self.available),
            "multi_ready": self.multi_pipeline is not None,
        }

    def recognize_single(self, points: list[tuple[int, int, int]]) -> dict[str, Any]:
        if not self.selected:
            raise RuntimeError("No hanzi model is available.")
        recognizer = self.loaded[self.selected]
        t0 = time.perf_counter()
        raw = render_strokes(points, canvas_size=128, thickness=3)
        blurred = gaussian_soft_blur(raw)
        if recognizer.model_type in ("strokeformer", "traj_only"):
            seq_feat, seq_mask, _ = points_to_seq_features(points, max_len=768)
            ids, chars, confs = recognizer.predict_with_traj(blurred, seq_feat, seq_mask, top_k=5)
        else:
            ids, chars, confs = recognizer.predict(blurred, top_k=5)
        previews = save_hanzi_debug(self.runtime_dir, raw, blurred)
        return {
            "model_name": self.selected,
            "model_type": recognizer.model_type,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "candidates": [
                {
                    "id": int(ids[index]),
                    "char": chars[index],
                    "conf": round(confs[index] * 100.0, 2),
                }
                for index in range(len(ids))
            ],
            "previews": previews,
        }

    def recognize_chat_ime(self, points: list[tuple[int, int, int]]) -> dict[str, Any]:
        model_name = "Swin" if "Swin" in self.available else self.selected
        if not model_name:
            raise RuntimeError("No hanzi model is available for chat IME.")
        if model_name not in self.loaded:
            self.select(model_name)
        recognizer = self.loaded[model_name]
        raw = render_strokes(points, canvas_size=128, thickness=3)
        blurred = gaussian_soft_blur(raw)
        ids, chars, confs = recognizer.predict(blurred, top_k=5)
        return {
            "model_name": model_name,
            "candidates": [
                {
                    "id": int(ids[index]),
                    "char": chars[index],
                    "conf": round(confs[index] * 100.0, 2),
                }
                for index in range(len(ids))
            ],
        }

    def recognize_multi(self, points: list[tuple[int, int, int]]) -> dict[str, Any]:
        if self.multi_pipeline is None:
            raise RuntimeError("Multi-hanzi pipeline is unavailable.")
        debug_dir = self.runtime_dir / "multi_debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        for path in debug_dir.glob("*"):
            if path.is_file():
                path.unlink()
        t0 = time.perf_counter()
        final_text, results = self.multi_pipeline.recognize_multi(points, debug_dir=str(debug_dir))
        stamp = str(int(time.time() * 1000))
        previews = {
            "full_render": f"/api/debug/multi/full_render.png?t={stamp}" if (debug_dir / "full_render.png").exists() else "",
            "yolo_boxes": f"/api/debug/multi/yolo_boxes.png?t={stamp}" if (debug_dir / "yolo_boxes.png").exists() else "",
            "chars": [
                f"/api/debug/multi/{path.name}?t={stamp}"
                for path in sorted(debug_dir.glob("char_*_align128.png"))[: len(results)]
            ],
        }
        return {
            "text": final_text,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "model_name": "MultiHanzi",
            "items": [
                {
                    "char": item.char,
                    "conf": round(item.conf * 100.0, 2),
                    "bbox": list(item.bbox),
                }
                for item in results
            ],
            "previews": previews,
        }
