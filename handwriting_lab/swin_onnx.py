"""RK3588 上使用原权重的 FP32 Swin 推理。"""
import json
import logging

import numpy as np

LOGGER = logging.getLogger("uvicorn.error")
TOP1_RECHECK_MARGIN = .02
NPU_RECHECK_MARGIN = .80


class OnnxSwin:
    def __init__(self, directory, labels_path, load_pytorch, *, use_npu=False):
        self.session = self._session(directory / "swin_fp32.onnx")
        labels = json.loads(labels_path.read_text(encoding="utf-8"))["id_to_char"]
        self.labels = dict(enumerate(labels)) if isinstance(labels, list) else {int(i): char for i, char in labels.items()}
        self.load_pytorch = load_pytorch
        self.pytorch = None
        self.backbone = None
        self.tail = None
        self.npu_directory = directory if use_npu else None

    def _load_backbone(self):
        directory = self.npu_directory
        if directory is None:
            return
        self.npu_directory = None
        try:
            from rk3588 import RknnSwinBackbone

            self.tail = self._session(directory / "swin_tail_fp32.onnx")
            self.backbone = RknnSwinBackbone(directory / "swin_backbone.rknn")
        except Exception as error:
            self.tail = None
            LOGGER.warning("无法启用 Swin NPU 特征提取，改用完整 FP32：%s", error)
        else:
            LOGGER.info("Swin 已启用 RK3588 NPU 特征提取")

    @staticmethod
    def _session(path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    @property
    def backend(self):
        return "hybrid" if self.backbone is not None else "cpu"

    @staticmethod
    def _run(session, name, tensor, *, embeddings):
        outputs = ["logits"]
        if embeddings and any(output.name == "embedding" for output in session.get_outputs()):
            outputs.append("embedding")
        logits, *vectors = session.run(outputs, {name: tensor})
        if logits.shape != (len(tensor), 7356) or not np.isfinite(logits).all():
            raise RuntimeError("Swin ONNX 返回的输出无效")
        embedding = vectors[0] if vectors else None
        if embedding is not None and (embedding.shape != (len(tensor), 768) or not np.isfinite(embedding).all()):
            embedding = None
        return logits, embedding

    def _logits(self, tensor, *, use_npu, embeddings):
        if use_npu:
            self._load_backbone()
        if use_npu and self.backbone is not None:
            try:
                features = self.backbone.predict_many(tensor)
                logits, vectors = self._run(self.tail, "features", features, embeddings=embeddings)
                top2 = np.partition(logits, -2, axis=1)[:, -2:]
                recheck = top2[:, 1] - top2[:, 0] <= NPU_RECHECK_MARGIN
                if recheck.any():
                    checked, exact = self._run(self.session, "image", tensor[recheck], embeddings=embeddings)
                    logits[recheck] = checked
                    if vectors is not None:
                        if exact is None:
                            vectors = None
                        else:
                            vectors[recheck] = exact
                return logits, vectors, ~recheck
            except Exception as error:
                LOGGER.warning("Swin NPU 推理不可用，改用完整 FP32：%s", error)
                self.backbone.release()
                self.backbone = None
                self.tail = None
        logits, vectors = self._run(self.session, "image", tensor, embeddings=embeddings)
        return logits, vectors, np.zeros(len(tensor), dtype=bool)

    def _pytorch_predict(self, image, top_k):
        if self.pytorch is None:
            self.pytorch = self.load_pytorch()
        return self.pytorch.predict(image, top_k=top_k)

    def predict(self, image, top_k=5):
        return self.predict_many([image], top_k)[0]

    def predict_fp32(self, image, top_k=5):
        return self.predict_many([image], top_k, use_npu=False)[0]

    def predict_many(self, images, top_k=5, *, use_npu=True):
        results, _, _ = self._predict_many(images, top_k, use_npu=use_npu, embeddings=False)
        return results

    def predict_many_with_embeddings(self, images, top_k=5):
        return self._predict_many(images, top_k, use_npu=True, embeddings=True)

    def _predict_many(self, images, top_k, *, use_npu, embeddings):
        if not images:
            return [], None, None
        if self.session is None:
            return [self._pytorch_predict(image, top_k) for image in images], None, None

        try:
            tensor = np.asarray(images, dtype=np.float32)[:, None, :, :] / 255.0
            logits, vectors, approximate = self._logits(tensor, use_npu=use_npu, embeddings=embeddings)
        except Exception as error:
            LOGGER.warning("Swin ONNX 推理不可用，改用 PyTorch：%s", error)
            self.session = None
            return [self._pytorch_predict(image, top_k) for image in images], None, None

        results = []
        for image, row in zip(images, logits, strict=True):
            order = np.argsort(-row, kind="stable")
            if row[order[0]] - row[order[1]] <= TOP1_RECHECK_MARGIN:
                results.append(self._pytorch_predict(image, top_k))
                continue
            ids = order[:top_k].tolist()
            exp = np.exp(row - row[order[0]])
            probabilities = exp / exp.sum()
            results.append((ids, [self.labels.get(i, f"ID:{i}") for i in ids], probabilities[ids].tolist()))
        return results, vectors, approximate
