"""板端模型对比的批量推理适配。"""
import hashlib
import json
import logging

import numpy as np

LOGGER = logging.getLogger("uvicorn.error")
VIT_RECHECK_MARGIN = .8
STROKE_NPU_RECHECK_MARGIN = .8
STROKE_FP32_RECHECK_MARGIN = .02


def check_checkpoints(metadata, **checkpoints):
    expected = json.loads(metadata.read_text(encoding="utf-8"))
    for name, path in checkpoints.items():
        with path.open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual not in expected[name]:
            raise ValueError(f"{name} 的转换模型与当前权重不匹配")


def session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def read_labels(path):
    labels = json.loads(path.read_text(encoding="utf-8"))["id_to_char"]
    return dict(enumerate(labels)) if isinstance(labels, list) else {int(i): label for i, label in labels.items()}


def candidates(row, order, labels, top_k):
    ids = order[:top_k].tolist()
    exp = np.exp(row - row[order[0]])
    probabilities = exp / exp.sum()
    return ids, [labels.get(i, f"ID:{i}") for i in ids], probabilities[ids].tolist()


class CompareViT:
    def __init__(self, directory, path, labels, load_pytorch):
        check_checkpoints(directory / "vit_compare.json", vit=path)
        self.head = session(directory / "vit_head_fp32.onnx")
        self.labels = read_labels(labels)
        self.load_pytorch = load_pytorch
        self.pytorch = None
        self.backbone_path = directory / "vit_embedding.rknn"
        self.backbone = None

    def predict(self, image, top_k=5):
        if self.pytorch is None:
            model = self.load_pytorch()
            if not model.is_loaded():
                raise RuntimeError("模型权重未能加载。")
            self.pytorch = model
        return self.pytorch.predict(image, top_k=top_k)

    def predict_many(self, images, top_k=5):
        if not images:
            return [], "cpu"
        if self.head is not None:
            try:
                if self.backbone is None:
                    from rk3588 import RknnSwinBackbone
                    self.backbone = RknnSwinBackbone(self.backbone_path, output_shape=(1, 768))
                batch = np.asarray(images, dtype=np.float32)[:, None, :, :] / 255.0
                embedding = self.backbone.predict_many(batch)
                logits = self.head.run(["logits"], {"embedding": embedding})[0]
                if logits.shape != (len(images), 7356) or not np.isfinite(logits).all():
                    raise RuntimeError("ViT 分类模型输出无效")
            except Exception as error:
                LOGGER.warning("ViT NPU 推理不可用，改用 PyTorch：%s", error)
                self.head = None
                if self.backbone is not None:
                    self.backbone.release()
                    self.backbone = None
            else:
                predictions = []
                hybrid = False
                for image, row in zip(images, logits, strict=True):
                    order = np.argsort(-row, kind="stable")
                    if row[order[0]] - row[order[1]] <= VIT_RECHECK_MARGIN:
                        predictions.append(self.predict(image, top_k))
                    else:
                        predictions.append(candidates(row, order, self.labels, top_k))
                        hybrid = True
                return predictions, "hybrid" if hybrid else "cpu"
        return [self.predict(image, top_k) for image in images], "cpu"


class SharedStrokeFormer:
    def __init__(self, directory, path, swin_path, labels, load_pytorch):
        check_checkpoints(directory / "stroke_shared.json", strokeformer=path, swin=swin_path)
        self.session = session(directory / "stroke_fusion_fp32.onnx")
        self.labels = read_labels(labels)
        self.load_pytorch = load_pytorch
        self.pytorch = None

    def predict_with_traj(self, image, features, mask, top_k=5):
        if self.pytorch is None:
            model = self.load_pytorch()
            if not model.is_loaded():
                raise RuntimeError("模型权重未能加载。")
            self.pytorch = model
        return self.pytorch.predict_with_traj(image, features, mask, top_k=top_k)

    def predict_with_embeddings(self, inputs, embedding, approximate, top_k=5):
        if not inputs:
            return [], "cpu"
        if self.session is None:
            return [self.predict_with_traj(*item, top_k=top_k) for item in inputs], "cpu"
        try:
            mask = np.stack([item[2] for item in inputs])
            stop = np.flatnonzero(mask.any(axis=0))[-1] + 1
            sequence = np.stack([item[1][:stop] for item in inputs])
            logits = self.session.run(["logits"], {"embedding": embedding, "sequence": sequence,
                                                    "mask": mask[:, :stop]})[0]
            if logits.shape != (len(inputs), 7356) or not np.isfinite(logits).all():
                raise RuntimeError("StrokeFormer 融合模型输出无效")
        except Exception as error:
            LOGGER.warning("StrokeFormer 融合推理不可用，改用 PyTorch：%s", error)
            self.session = None
            return [self.predict_with_traj(*item, top_k=top_k) for item in inputs], "cpu"

        results = []
        hybrid = False
        for row, item, npu in zip(logits, inputs, approximate, strict=True):
            order = np.argsort(-row, kind="stable")
            margin = STROKE_NPU_RECHECK_MARGIN if npu else STROKE_FP32_RECHECK_MARGIN
            if row[order[0]] - row[order[1]] <= margin:
                results.append(self.predict_with_traj(*item, top_k=top_k))
            else:
                results.append(candidates(row, order, self.labels, top_k))
                hybrid |= bool(npu)
        return results, "hybrid" if hybrid else "cpu"
