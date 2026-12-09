"""RK3588 推理适配。输入预处理和类别顺序与 CPU 模型一致。"""
from concurrent.futures import ThreadPoolExecutor
import json
import logging

import numpy as np


class RknnModel:
    def __init__(self, path, *, core_mask=None):
        # Lite 2.2.0 导入时会重设 Python 日志级别名，导致随后导入 PyTorch 失败。
        levels = logging.getLevelNamesMapping()
        display_names = {level: logging.getLevelName(level) for level in levels.values()}
        try:
            from rknnlite.api import RKNNLite
        finally:
            if logging.getLevelNamesMapping() != levels:
                for name, level in levels.items():
                    logging.addLevelName(level, name)
                for level, name in display_names.items():
                    logging.addLevelName(level, name)

        self.runtime = RKNNLite()
        try:
            status = self.runtime.load_rknn(str(path))
            if status != 0:
                raise RuntimeError(f"无法读取 {path.name}，返回值 {status}")
            status = self.runtime.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO if core_mask is None else core_mask)
            if status != 0:
                raise RuntimeError(f"NPU 初始化返回 {status}")
        except Exception:
            self.release()
            raise

    def _infer(self, tensor, shape):
        outputs = self.runtime.inference([tensor], data_type=["float32"], data_format=["nhwc"])
        if not outputs or outputs[0].shape != shape or not np.isfinite(outputs[0]).all():
            raise RuntimeError("RKNN 返回的输出无效")
        return outputs[0]

    def release(self):
        self.runtime.release()


class RknnResNet18(RknnModel):
    def __init__(self, path, labels_path):
        labels = json.loads(labels_path.read_text(encoding="utf-8"))["id_to_char"]
        self.labels = dict(enumerate(labels)) if isinstance(labels, list) else {int(k): v for k, v in labels.items()}
        super().__init__(path)

    def predict(self, image, top_k=5):
        tensor = image.astype(np.float32)[None, :, :, None] / 255.0
        logits = self._infer(tensor, (1, 7356))[0]
        exp = np.exp(logits - logits.max())
        probabilities = exp / exp.sum()
        ids = np.argsort(-probabilities, kind="stable")[:top_k].tolist()
        return ids, [self.labels.get(i, f"ID:{i}") for i in ids], probabilities[ids].tolist()


class RknnSwinBackbone:
    def __init__(self, path, *, output_shape=(1, 4, 4, 768)):
        self.path = path
        self.output_shape = output_shape
        self.cores = (1, 2, 4)
        self.models = [RknnModel(path, core_mask=self.cores[0])]
        self.pool = ThreadPoolExecutor(max_workers=len(self.cores), thread_name_prefix="image-npu")

    def _extract(self, model, batch):
        return [model._infer(np.ascontiguousarray(image.transpose(1, 2, 0)[None]), self.output_shape)
                for image in batch]

    def predict_many(self, batch):
        count = min(len(batch), len(self.cores))
        while len(self.models) < count:
            self.models.append(RknnModel(self.path, core_mask=self.cores[len(self.models)]))
        if count == 1:
            return self._extract(self.models[0], batch)[0]
        # 同一上下文只由一个线程操作，合并时恢复每个字在输入中的顺序。
        groups = list(self.pool.map(self._extract, self.models[:count], [batch[i::count] for i in range(count)]))
        return np.concatenate([groups[i % count][i // count] for i in range(len(batch))])

    def release(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        for model in self.models:
            model.release()


class RknnDenseDetector(RknnModel):
    canvas_shape = (256, 640)

    def __init__(self, path):
        import torch
        from ultralytics.utils.tal import make_anchors

        height, width = self.canvas_shape
        strides = (8, 16, 32)
        levels = [torch.empty(1, 1, height // stride, width // stride) for stride in strides]
        anchors, scales = make_anchors(levels, strides, 0.5)
        self.anchors = anchors.T.unsqueeze(0)
        self.scales = scales.T
        super().__init__(path)

    def predict(self, image, *, conf, iou, end2end):
        import torch
        from ultralytics.utils import nms, ops
        from ultralytics.utils.tal import dist2bbox

        if image.shape != self.canvas_shape:
            raise ValueError("密集字框模型需要 256×640 画板")
        tensor = np.repeat(image[None, :, :, None], 3, axis=3).astype(np.float32) / 255.0
        raw = torch.from_numpy(self._infer(tensor, (1, 5, 3360)))
        # 用 FP32 解码距离，避免在 NPU 的 FP16 输出上乘步幅时溢出。
        boxes = dist2bbox(raw[:, :4], self.anchors, xywh=True, dim=1) * self.scales
        prediction = torch.cat((boxes, raw[:, 4:].sigmoid()), dim=1)
        boxes = nms.non_max_suppression(prediction, conf, iou, end2end=end2end)[0]
        ops.clip_boxes(boxes[:, :4], image.shape)
        return boxes[:, :5].tolist()
