"""正式模型统一推理接口。权重只从当前项目读取，不连接串口。"""
from __future__ import annotations

import logging
import os
from dataclasses import asdict
from functools import partial
from itertools import islice
from math import log
from pathlib import Path
import time

import cv2
import numpy as np

from preprocessing import (MULTI_CANVAS_SHAPE, TRAJECTORY_MAX_POINTS, digit8, digit28, limit_traj_only_points, png_url,
                           render_assigned_glyph, render_multi, render_single, strokes_in_box, trajectory_features,
                           validate_strokes)

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"
LOGGER = logging.getLogger("uvicorn.error")
MODEL_SPECS = {
    "knn": {"name": "课程 KNN · 3近邻", "modes": ["digit"], "file": None},
    "perceptron": {"name": "感知机", "modes": ["digit"], "file": "perceptron_weights.npz"},
    "fnn": {"name": "FNN · 全连接网络", "modes": ["digit"], "file": "fnn_weights.npz"},
    "emnist": {"name": "EMNIST · 62类字符", "modes": ["character"], "file": "emnist_weights.npz"},
    "resnet18": {"name": "ResNet18", "modes": ["hanzi"], "file": "hanzi_resnet18.pth"},
    "vit": {"name": "ViT", "modes": ["hanzi"], "file": "hanzi_vit.pth"},
    "swin": {"name": "Swin", "modes": ["hanzi"], "file": "hanzi_swin.pth"},
    "strokeformer": {"name": "StrokeFormer · 图像＋轨迹", "modes": ["hanzi"], "file": "strokeformer.pth"},
    "traj_only": {"name": "TrajOnly · 纯轨迹", "modes": ["hanzi"], "file": "traj_only.pth"},
}
TRAJECTORY_MODELS = {"strokeformer", "traj_only"}
YOLO_WEIGHTS = "yolo_hanzi.pt"
DENSE_YOLO_WEIGHTS = "yolo_hanzi_dense.pt"
DEFAULT_YOLO_DETECTOR = "yolo_dense"
YOLO_DETECTORS = {
    "yolo": (YOLO_WEIGHTS, {"conf": .30}),
    "yolo_dense": (DENSE_YOLO_WEIGHTS, {"conf": .55, "iou": .75, "end2end": False}),
}
TRAJ_DENSITY_RELEASES = ("traj_only_density_v2.pth", "traj_only_density_v1.pth")
TRAJ_BRIDGE_WEIGHTS = "traj_bridge_cut_v1.pt"
TRAJ_BRIDGE_THRESHOLD = .96
MULTI_RECOGNIZERS = {f"yolo_{key}": key for key, spec in MODEL_SPECS.items() if "hanzi" in spec["modes"]}
MODEL_SPECS.update({
    key: {"name": f"YOLO ＋ {MODEL_SPECS[recognizer]['name']}", "modes": ["multi"],
          "file": DENSE_YOLO_WEIGHTS}
    for key, recognizer in MULTI_RECOGNIZERS.items()
})


def sorted_boxes(boxes):
    return sorted(boxes, key=lambda b: (b[0] + b[2]) / 2)[:6]


def crop_and_align(image, box, out_size=128, margin=.15):
    x1, y1, x2, y2 = map(int, box[:4])
    if x2 <= x1 or y2 <= y1:
        raise ValueError("检测框为空。")
    pad = int(max(x2 - x1, y2 - y1) * margin)
    height, width = image.shape[:2]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(width, x2 + pad), min(height, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("检测框为空。")
    crop = image[y1:y2, x1:x2]
    coords = cv2.findNonZero(np.uint8(crop > 30))
    if coords is None:
        return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    fx, fy, fw, fh = cv2.boundingRect(coords)
    tight = crop[fy:fy + fh, fx:fx + fw]
    scale = out_size * .86 / max(tight.shape)
    new_w, new_h = max(1, int(fw * scale)), max(1, int(fh * scale))
    resized = cv2.resize(tight, (new_w, new_h), interpolation=cv2.INTER_AREA)
    result = np.zeros((out_size, out_size), dtype=np.uint8)
    ox, oy = (out_size - new_w) // 2, (out_size - new_h) // 2
    result[oy:oy + new_h, ox:ox + new_w] = resized
    return result


class ModelEngine:
    def __init__(self):
        self.loaded = {}
        self.use_rknn = os.environ.get("HANDWRITING_RKNN") == "1"
        self.use_swin_onnx = os.environ.get("HANDWRITING_SWIN_ONNX") == "1"
        self.use_swin_npu = self.use_rknn and os.environ.get("HANDWRITING_SWIN_NPU") == "1"
        self.use_traj_onnx = os.environ.get("HANDWRITING_TRAJ_ONNX") == "1"
        self.use_compare_onnx = os.environ.get("HANDWRITING_COMPARE_ONNX") == "1"
        self.accelerators = {}
        self.train_images = None
        self.train_labels = None
        self.torch_configured = False
        self.traj_density_override = os.environ.get("TRAJ_ONLY_DENSITY_CHECKPOINT")
        self.traj_density_checkpoint = None

    def registry(self):
        entries = []
        for key, spec in MODEL_SPECS.items():
            available = self._model_path(key).is_file() if spec["file"] else (BASE / "data/digits.npz").is_file()
            recognizer = MULTI_RECOGNIZERS.get(key)
            loaded = self._is_loaded(key)
            if recognizer:
                available = (available and self._model_path(recognizer).is_file()
                             and self._model_path("traj_only").is_file() and (MODELS / TRAJ_BRIDGE_WEIGHTS).is_file())
                loaded = any(self._is_loaded(detector) for detector in YOLO_DETECTORS) and self._is_loaded(recognizer)
            entries.append({"id": key, **spec, "available": available, "loaded": loaded})
        return entries

    def _is_loaded(self, model_id):
        return model_id in self.loaded or self.accelerators.get(model_id) is not None

    def _try_rknn(self, model_id, image, **options):
        if not self.use_rknn:
            return None
        try:
            if model_id not in self.accelerators:
                from rk3588 import RknnDenseDetector, RknnResNet18
                directory = MODELS / "rk3588"
                if model_id == "resnet18":
                    model = RknnResNet18(directory / "resnet18.rknn", MODELS / "label_map.json")
                else:
                    self._torch()
                    model = RknnDenseDetector(directory / "yolo_hanzi_dense_raw.rknn")
                self.accelerators[model_id] = model
                LOGGER.info("%s 已启用 RK3588 NPU", model_id)
            model = self.accelerators[model_id]
            if model is not None:
                return model.predict(image, **options)
        except Exception as error:
            LOGGER.warning("%s 的 RKNN 推理不可用，改用 CPU：%s", model_id, error)
            model = self.accelerators.get(model_id)
            self.accelerators[model_id] = None
            if model is not None:
                model.release()
        return None

    def _model_path(self, model_id):
        if model_id == "traj_only":
            if self.traj_density_override == "legacy":
                return MODELS / MODEL_SPECS[model_id]["file"]
            if self.traj_density_override:
                return Path(self.traj_density_override)
            for name in TRAJ_DENSITY_RELEASES:
                release = MODELS / name
                if release.is_file():
                    return release
        return MODELS / MODEL_SPECS[model_id]["file"]

    def _torch(self):
        import torch
        if not self.torch_configured:
            torch.set_num_threads(min(4, os.cpu_count() or 1))
            self.torch_configured = True
        return torch

    def _load(self, model_id):
        traj_path = self._model_path(model_id) if model_id == "traj_only" else None
        density = traj_path if traj_path != MODELS / MODEL_SPECS["traj_only"]["file"] else None
        if model_id in self.loaded and (model_id != "traj_only" or self.traj_density_checkpoint == density):
            return self.loaded[model_id]
        if model_id == "knn":
            from sklearn.neighbors import KNeighborsClassifier
            with np.load(BASE / "data/digits.npz") as data:
                train = data["split"] == "train"
                self.train_images, self.train_labels = data["images"][train], data["label"][train]
            features = self.train_images.astype(np.float64).reshape(-1, 64) / 16.0
            model = KNeighborsClassifier(n_neighbors=3).fit(features, self.train_labels)
        elif model_id in ("perceptron", "fnn", "emnist"):
            with np.load(MODELS / MODEL_SPECS[model_id]["file"]) as weights:
                model = {key: weights[key].copy() for key in weights.files}
        elif model_id in YOLO_DETECTORS:
            self._torch()
            os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE / "runtime/.ultralytics"))
            os.environ.setdefault("YOLO_AUTOINSTALL", "false")
            os.environ.setdefault("YOLO_OFFLINE", "true")
            Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
            from ultralytics import YOLO
            model = YOLO(str(MODELS / YOLO_DETECTORS[model_id][0]))
        elif model_id == "traj_bridge_cut":
            from vendor.bridge_cut_model import BridgeNet
            path = MODELS / TRAJ_BRIDGE_WEIGHTS
            if not path.is_file():
                raise RuntimeError("缺少多字识别的跨字切点权重。")
            checkpoint = self._torch().load(path, map_location="cpu", weights_only=True)
            model = BridgeNet().eval()
            model.load_state_dict(checkpoint["model"])
        else:
            torch = self._torch()
            from vendor.hanzi_model import HanziRecognizer
            path = traj_path if traj_path is not None else self._model_path(model_id)
            if density is not None:
                checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                if (checkpoint.get("model_type") != "traj_only"
                        or checkpoint.get("density_release") != "direct_768"):
                    raise ValueError("所选权重未通过 TrajOnly 768 点发布校验。")
                del checkpoint
            label_map = MODELS / "label_map.json"
            load_pytorch = partial(HanziRecognizer, str(path), str(label_map))
            model = None
            if model_id == "swin" and self.use_swin_onnx:
                model = self._load_swin_onnx(label_map, load_pytorch)
            elif (model_id == "traj_only" and self.use_traj_onnx and not self.traj_density_override
                  and path.name == TRAJ_DENSITY_RELEASES[0]):
                model = self._load_traj_onnx(path, label_map, load_pytorch)
            elif self.use_compare_onnx and model_id in ("vit", "strokeformer"):
                model = self._load_compare_onnx(model_id, path, label_map, load_pytorch)
            if model is None:
                model = load_pytorch()
                if not model.is_loaded():
                    raise RuntimeError("模型权重未能加载。")
            if model_id == "traj_only":
                self.traj_density_checkpoint = density
        self.loaded[model_id] = model
        return model

    def _load_swin_onnx(self, label_map, load_pytorch):
        try:
            from swin_onnx import OnnxSwin
            model = OnnxSwin(MODELS / "rk3588", label_map, load_pytorch, use_npu=self.use_swin_npu)
        except Exception as error:
            LOGGER.warning("无法加载 Swin ONNX，改用 PyTorch：%s", error)
            return None
        LOGGER.info("Swin 已启用 ARM FP32 ONNX Runtime")
        return model

    def _load_traj_onnx(self, path, label_map, load_pytorch):
        try:
            from traj_onnx import OnnxTrajOnly
            model = OnnxTrajOnly(MODELS / "rk3588", path, label_map, load_pytorch)
        except Exception as error:
            LOGGER.warning("无法加载 TrajOnly ONNX，改用 PyTorch：%s", error)
            return None
        LOGGER.info("TrajOnly 已启用可变轨迹长度 FP32 ONNX Runtime")
        return model

    def _load_compare_onnx(self, model_id, path, label_map, load_pytorch):
        try:
            from compare_onnx import CompareViT, SharedStrokeFormer

            directory = MODELS / "rk3588"
            if model_id == "strokeformer":
                return SharedStrokeFormer(directory, path, self._model_path("swin"), label_map, load_pytorch)
            if self.use_rknn:
                return CompareViT(directory, path, label_map, load_pytorch)
        except Exception as error:
            LOGGER.warning("无法加载 %s 对比推理，改用 PyTorch：%s", model_id, error)
        return None

    def recognize(self, mode, model_id, strokes, compare=False, detector_id=DEFAULT_YOLO_DETECTOR):
        strokes = validate_strokes(strokes)
        if not strokes:
            raise ValueError("请先在画板上书写。")
        if model_id not in MODEL_SPECS or mode not in MODEL_SPECS[model_id]["modes"]:
            raise ValueError("该模型不适用于当前识别模式。")
        if mode == "multi" and detector_id not in YOLO_DETECTORS:
            raise ValueError("未知的 YOLO 检测器。")
        selected = [key for key, spec in MODEL_SPECS.items() if mode in spec["modes"]] if compare else [model_id]
        standalone_swin = mode == "hanzi" and model_id == "swin" and not compare
        detection, separated, detection_error, detection_ms = None, None, None, 0.
        if mode == "multi":
            start = time.perf_counter()
            try:
                detection = self._detect_multi(strokes, False, detector_id=detector_id)
                if detection[0]:
                    separated = self._multi_trajectory(detection[0], strokes, include_items="yolo_traj_only" in selected)
            except Exception as error:
                detection_error = error
            detection_ms = (time.perf_counter() - start) * 1000
        results = []
        shared = {} if mode == "multi" and compare and self.use_compare_onnx else None
        for key in selected:
            start = time.perf_counter()
            try:
                if mode == "multi":
                    if detection_error is not None:
                        raise detection_error
                    result = self._multi(MULTI_RECOGNIZERS[key], detection, separated=separated, shared=shared)
                    result["detector_id"] = detector_id
                    result["detector_backend"] = self._backend(detector_id)
                else:
                    result = self._predict(key, strokes, prefer_fp32=standalone_swin)
                result.setdefault("inference_backend", "cpu" if standalone_swin
                                  else self._backend(MULTI_RECOGNIZERS.get(key, key)))
            except Exception as error:
                result = {"text": "", "candidates": [], "error": str(error)}
            result.update(model_id=key, model_name=MODEL_SPECS[key]["name"],
                          time_ms=round(detection_ms + (time.perf_counter() - start) * 1000, 1))
            results.append(result)
        return results

    def _backend(self, model_id):
        if model_id == "swin" and getattr(self.loaded.get(model_id), "backend", None) == "hybrid":
            return "hybrid"
        return "npu" if self.accelerators.get(model_id) is not None else "cpu"

    def _predict(self, model_id, strokes, *, prefer_fp32=False):
        if model_id == "knn":
            model = self._load(model_id)
            image = digit8(strokes)
            features = image.reshape(1, 64) / 16
            probabilities = model.predict_proba(features)[0]
            classes = model.classes_
            order = np.argsort(-probabilities, kind="stable")[:5]
            candidates = [{"char": str(int(classes[i])), "score": float(probabilities[i]),
                           "votes": int(round(probabilities[i] * 3))} for i in order if probabilities[i] > 0]
            ids = model.kneighbors(features, return_distance=False)[0]
            neighbors = [{"char": str(int(self.train_labels[i])), "image": png_url(self.train_images[i], 16)} for i in ids]
            return {"text": str(int(model.predict(features)[0])), "candidates": candidates,
                    "preview": png_url(image, 16), "neighbors": neighbors, "score_kind": "votes"}
        if model_id in ("perceptron", "fnn", "emnist"):
            model = self._load(model_id)
            image = digit28(strokes)
            vector = image.astype(np.float32).reshape(1, 784) / 255
            if model_id == "perceptron":
                logits = vector @ model["W"].T + model["b"]
            else:
                b1, b2 = ("B1", "B2") if model_id == "emnist" else ("b1", "b2")
                hidden = np.maximum(0, vector @ model["W1"].T + model[b1])
                logits = hidden @ model["W2"].T + model[b2]
            exp = np.exp(logits[0] - logits[0].max())
            probabilities = exp / exp.sum()
            alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" if model_id == "emnist" else "0123456789"
            ids = np.argsort(-probabilities, kind="stable")[:5]
            candidates = [{"char": alphabet[i], "score": float(probabilities[i])} for i in ids]
            return {"text": candidates[0]["char"], "candidates": candidates, "preview": png_url(image), "score_kind": "softmax"}
        image = cv2.GaussianBlur(render_single(strokes).astype(np.float32), (3, 3), sigmaX=.5)
        model = self._load(model_id) if model_id != "resnet18" else None
        if prefer_fp32 and callable(getattr(type(model), "predict_fp32", None)):
            candidates = self._candidates(model.predict_fp32(image, top_k=5))
            counts = None
        else:
            candidates, counts = self._hanzi_candidates(model_id, model, image, strokes)
        result = {"text": candidates[0]["char"], "candidates": candidates,
                  "preview": png_url(image), "score_kind": "softmax"}
        if counts:
            result["point_counts"] = counts
        return result

    def _hanzi_candidates(self, model_id, model, image, strokes):
        counts = None
        if model_id in TRAJECTORY_MODELS:
            features, mask, counts = self._trajectory_input(model_id, strokes)
            ids, chars, scores = model.predict_with_traj(image, features, mask, top_k=5)
        else:
            prediction = self._try_rknn(model_id, image, top_k=5) if model_id == "resnet18" else None
            if prediction is None:
                model = model if model is not None else self._load(model_id)
                prediction = model.predict(image, top_k=5)
            ids, chars, scores = prediction
        return self._candidates((ids, chars, scores)), counts

    def _trajectory_input(self, model_id, strokes):
        counts = None
        pure_trajectory = model_id == "traj_only"
        direct = pure_trajectory and self.traj_density_checkpoint is not None
        collected = sum(map(len, strokes)) if pure_trajectory else 0
        limit = TRAJECTORY_MAX_POINTS
        features, mask, length = trajectory_features(strokes, max_len=max(limit, collected) if direct else limit)
        if pure_trajectory:
            if direct and length > limit:
                features, mask = limit_traj_only_points(features, mask, length, threshold=limit, target=limit)
                features, mask = features[:limit], mask[:limit]
            elif not direct:
                features, mask = limit_traj_only_points(features, mask, length)
            used = int(mask.sum())
            if used < collected:
                counts = {"collected": collected, "used": used}
        return features, mask, counts

    @staticmethod
    def _candidates(prediction):
        ids, chars, scores = prediction
        return [{"id": int(i), "char": char, "score": float(score)}
                for i, char, score in zip(ids, chars, scores)]

    def _detect_multi(self, strokes, needs_trajectory, *, detector_id="yolo"):
        image = render_multi(strokes)
        options = YOLO_DETECTORS[detector_id][1]
        boxes = self._try_rknn(detector_id, image, **options) if detector_id == "yolo_dense" else None
        if boxes is None:
            detector = self._load(detector_id)
            prediction = detector.predict(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), **options, imgsz=640,
                                          device="cpu", verbose=False, save=False)[0]
            boxes = [] if prediction.boxes is None else [
                box.xyxy[0].cpu().tolist() + [float(box.conf[0])] for box in prediction.boxes
            ]
        boxes = [[int(round(value)) for value in box[:4]] + [box[4]] for box in boxes]
        regions = []
        annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        for index, box in enumerate(sorted_boxes(boxes)):
            aligned = crop_and_align(image, box)
            trajectory = strokes_in_box(strokes, box, image.shape) if needs_trajectory else None
            regions.append((box[:4], aligned, png_url(aligned), trajectory))
            cv2.rectangle(annotated, tuple(box[:2]), tuple(box[2:4]), (215, 160, 40), 2)
            cv2.putText(annotated, str(index + 1), (box[0] + 3, max(15, box[1] + 16)), cv2.FONT_HERSHEY_SIMPLEX, .5, (215, 160, 40), 1)
        return regions, png_url(image), png_url(annotated)

    def _multi_item(self, model_id, model, region, trajectory, *, prediction=None):
        box, aligned, crop_preview, _ = region
        candidates, counts, error = [], None, None
        if prediction is not None:
            candidates = self._candidates(prediction)
        elif aligned is not None and (model_id not in TRAJECTORY_MODELS or trajectory):
            try:
                candidates, counts = self._hanzi_candidates(model_id, model, aligned, trajectory)
            except ValueError as failure:
                if model_id != "traj_only":
                    raise
                error = str(failure)
        first = candidates[0] if candidates else {"char": "□", "score": 0.0}
        item = {"char": first["char"], "score": first["score"], "bbox": box,
                "preview": crop_preview, "candidates": candidates}
        if counts:
            item["point_counts"] = counts
        if error:
            item["error"] = error
        return item

    def _multi_trajectory(self, regions, strokes, *, include_items):
        from vendor.bridge_cut_model import predict_windows, windows_for_line
        from vendor.glyph_assignment import AssignmentSettings, choose_recognition, prepare_strokes, separate_glyphs

        boxes = [region[0] for region in regions]
        best = {}
        if len(boxes) > 1:
            cutter = self._load("traj_bridge_cut")
            windows = windows_for_line(prepare_strokes(strokes, MULTI_CANVAS_SHAPE), boxes)
            while batch := list(islice(windows, 128)):
                for _, stroke, cut in predict_windows(cutter, batch, "cpu", floor=TRAJ_BRIDGE_THRESHOLD):
                    key = (stroke, cut[0], cut[1])
                    if key not in best or cut[-1] > best[key][-1]:
                        best[key] = cut
        proposals = {}
        for (stroke, _, _), cut in best.items():
            proposals.setdefault(stroke, []).append(cut)
        settings = AssignmentSettings(split=.15, cut_policy="strict")
        options = separate_glyphs(strokes, boxes, MULTI_CANVAS_SHAPE, settings, learned=proposals)
        changed = [i for i, glyph in enumerate(options[0].glyphs)
                   if any(option.glyphs[i] != glyph for option in options[1:])]
        cache = [{} for _ in regions]

        def trajectory_item(index, glyph):
            key = tuple(tuple((point["x"], point["y"]) for point in stroke) for stroke in glyph)
            if key not in cache[index]:
                model = self._load("traj_only") if glyph else None
                cache[index][key] = self._multi_item("traj_only", model, regions[index], glyph)
            return cache[index][key]

        scores = []
        if changed:
            for option in options:
                items = [trajectory_item(i, option.glyphs[i]) for i in changed]
                scores.append(sum(log(max(item["score"], 1e-12)) if item["candidates"] else -4.
                                  for item in items) / len(changed))
        chosen = options[choose_recognition(options, scores, settings)]
        items = None
        if include_items:
            items = [trajectory_item(i, glyph) for i, glyph in enumerate(chosen.glyphs)]
            for item, glyph in zip(items, chosen.glyphs, strict=True):
                item["preview"] = png_url(render_single(glyph))
        audit = {"threshold": TRAJ_BRIDGE_THRESHOLD, "cuts": [asdict(cut) for cut in chosen.cuts]}
        return chosen.glyphs, items, audit

    @staticmethod
    def _prepare_glyphs(regions, glyphs):
        cleaned = []
        for (box, _, _, _), glyph in zip(regions, glyphs, strict=True):
            aligned = crop_and_align(render_assigned_glyph(glyph), box) if glyph else None
            cleaned.append((box, aligned, png_url(aligned) if aligned is not None else "", glyph))
        return cleaned

    def _multi_predictions(self, model_id, model, cleaned, shared):
        present = [i for i, region in enumerate(cleaned) if region[1] is not None]
        images = [cleaned[i][1] for i in present]
        backend = None
        if model_id == "swin" and callable(getattr(type(model), "predict_many", None)):
            if shared is not None and callable(getattr(type(model), "predict_many_with_embeddings", None)):
                predictions, vectors, approximate = model.predict_many_with_embeddings(images)
                if vectors is not None:
                    shared["swin"] = (present, vectors, approximate)
            else:
                predictions = model.predict_many(images)
        elif shared is not None and model_id == "vit" and callable(getattr(type(model), "predict_many", None)):
            predictions, backend = model.predict_many(images)
        elif (shared is not None and model_id == "strokeformer" and "swin" in shared
              and callable(getattr(type(model), "predict_with_embeddings", None))):
            indices, vectors, approximate = shared["swin"]
            if indices != present:
                return {}, None
            inputs = [(image, *self._trajectory_input(model_id, cleaned[i][3])[:2])
                      for i, image in zip(present, images, strict=True)]
            predictions, backend = model.predict_with_embeddings(inputs, vectors, approximate)
        else:
            return {}, None
        return dict(zip(present, predictions, strict=True)), backend

    def _multi(self, model_id, detection, *, strokes=None, separated=None, shared=None):
        regions, preview, boxes_preview = detection
        model = self._load(model_id) if regions and model_id != "resnet18" else None
        audit = None
        backend = None
        if separated is None and regions and strokes is not None:
            separated = self._multi_trajectory(regions, strokes, include_items=model_id == "traj_only")
        if separated is not None:
            glyphs, trajectory_items, audit = separated
            if model_id == "traj_only":
                items = trajectory_items
            else:
                if shared is None:
                    cleaned = self._prepare_glyphs(regions, glyphs)
                else:
                    if "glyphs" not in shared:
                        shared["glyphs"] = self._prepare_glyphs(regions, glyphs)
                    cleaned = shared["glyphs"]
                predictions, backend = self._multi_predictions(model_id, model, cleaned, shared)
                items = [self._multi_item(model_id, model, region, region[3], prediction=predictions.get(i))
                         for i, region in enumerate(cleaned)]
        else:
            items = [self._multi_item(model_id, model, region, region[3]) for region in regions]
        message = ""
        if not items:
            message = "未检测到文字，请将汉字写大、分开并横向排列。"
        elif any(item.get("error") for item in items):
            message = "□ 表示该字的轨迹无法处理或字框内没有可识别的轨迹。"
        elif any(not item["candidates"] for item in items):
            message = "□ 表示字框内没有可识别的轨迹。"
        result = {"text": "".join(item["char"] for item in items), "items": items,
                  "candidates": [], "preview": preview, "boxes_preview": boxes_preview, "message": message}
        if backend is not None:
            result["inference_backend"] = backend
        if audit is not None:
            result["trajectory_separation"] = audit
        return result
