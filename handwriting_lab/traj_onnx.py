"""使用可变轨迹长度运行已发布的 TrajOnly FP32 模型。"""
import hashlib
import json
import logging

import numpy as np

LOGGER = logging.getLogger("uvicorn.error")


class OnnxTrajOnly:
    def __init__(self, directory, checkpoint, labels_path, load_pytorch):
        import onnxruntime as ort

        metadata = json.loads((directory / "traj_only_fp32.json").read_text(encoding="utf-8"))
        with checkpoint.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if metadata["checkpoint_sha256"] != digest:
            raise ValueError("TrajOnly ONNX 与当前轨迹权重不匹配")

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory / "traj_only_fp32.onnx"),
                                           sess_options=options, providers=["CPUExecutionProvider"])
        labels = json.loads(labels_path.read_text(encoding="utf-8"))["id_to_char"]
        self.labels = dict(enumerate(labels)) if isinstance(labels, list) else {int(i): char for i, char in labels.items()}
        self.load_pytorch = load_pytorch
        self.pytorch = None

    def _pytorch_predict(self, image, features, mask, top_k):
        if self.pytorch is None:
            self.pytorch = self.load_pytorch()
        return self.pytorch.predict_with_traj(image, features, mask, top_k=top_k)

    def predict_with_traj(self, image, features, mask, top_k=5):
        valid = np.flatnonzero(mask)
        if self.session is None or not valid.size:
            return self._pytorch_predict(image, features, mask, top_k)

        # 只去掉末尾被掩码的点，保留真实点的位置编码与掩码。
        stop = valid[-1] + 1
        try:
            logits = self.session.run(["logits"], {"sequence": features[None, :stop], "mask": mask[None, :stop]})[0]
            if logits.shape != (1, 7356) or not np.isfinite(logits).all():
                raise RuntimeError("TrajOnly ONNX 返回的输出无效")
        except Exception as error:
            LOGGER.warning("TrajOnly ONNX 推理不可用，改用 PyTorch：%s", error)
            self.session = None
            return self._pytorch_predict(image, features, mask, top_k)

        row = logits[0]
        order = np.argsort(-row, kind="stable")
        if row[order[0]] - row[order[1]] <= .02:
            return self._pytorch_predict(image, features, mask, top_k)
        ids = order[:top_k].tolist()
        exp = np.exp(row - row[order[0]])
        probabilities = exp / exp.sum()
        return ids, [self.labels.get(i, f"ID:{i}") for i in ids], probabilities[ids].tolist()
