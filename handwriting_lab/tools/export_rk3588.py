"""导出 RK3588 部署用的 RKNN 和 FP32 ONNX 模型。"""
import argparse
from copy import deepcopy
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import MethodType

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("resnet18", "yolo_hanzi_dense_raw")


def dense_raw_head(head, features):
    import torch

    raw = head.forward_head(features, **head.one2many)
    return torch.cat((raw["boxes"], raw["scores"]), dim=1)


def export_onnx(directory):
    import torch
    from ultralytics import YOLO

    sys.path.insert(0, str(ROOT))
    from engine import ModelEngine

    resnet = ModelEngine()._load("resnet18").model
    detector = YOLO(str(ROOT / "models/yolo_hanzi_dense.pt")).model.eval()
    head = detector.model[-1]
    if head.reg_max != 1 or head.nc != 1 or head.stride.tolist() != [8, 16, 32]:
        raise ValueError("密集 YOLO 权重与部署端的字框解码配置不一致")
    head.end2end = False
    detector.fuse(verbose=False)
    head.forward = MethodType(dense_raw_head, head)
    for name, model, shape in zip(NAMES, (resnet, detector), ((1, 1, 128, 128), (1, 3, 256, 640))):
        torch.onnx.export(model, torch.zeros(shape), directory / f"{name}.onnx",
                          input_names=["image"], output_names=["output"], opset_version=12, dynamo=False)


def compile_rknn(directory, names=NAMES):
    from rknn.api import RKNN

    for name in names:
        compiler = RKNN()
        try:
            if (compiler.config(target_platform="rk3588") != 0
                    or compiler.load_onnx(model=str(directory / f"{name}.onnx")) != 0
                    or compiler.build(do_quantization=False) != 0
                    or compiler.export_rknn(str(directory / f"{name}.rknn")) != 0):
                raise RuntimeError(f"RKNN 编译失败：{name}")
        finally:
            compiler.release()


def expose_swin_embedding(path):
    import onnx

    graph = onnx.load(path)
    head = next(node for node in graph.graph.node if "logits" in node.output)
    if head.op_type != "Gemm":
        raise ValueError("Swin 分类头与特征导出配置不一致")
    graph.graph.node.append(onnx.helper.make_node("Identity", [head.input[0]], ["embedding"]))
    graph.graph.output.append(onnx.helper.make_tensor_value_info("embedding", onnx.TensorProto.FLOAT, ["glyphs", 768]))
    onnx.checker.check_model(graph)
    onnx.save(graph, path)


def export_swin_onnx(directory):
    import onnx
    from onnxsim import simplify
    import torch
    from torch import nn

    sys.path.insert(0, str(ROOT))
    from engine import ModelEngine

    class SwinStages(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.features = model.features

        def forward(self, image):
            stages = []
            for stage in self.features:
                image = stage(image)
                stages.append(image)
            return tuple(stages)

    class SwinTail(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.stage, self.norm, self.head = deepcopy(model.features[7]), model.norm, model.head
            for block in self.stage:
                block.attn = CompactWindowAttention(block.attn)

        def forward(self, features):
            return self.head(self.norm(self.stage(features)).mean(dim=(1, 2)))

    class CompactWindowAttention(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.qkv, self.proj = original.qkv, original.proj
            self.heads = original.num_heads
            self.channels = self.qkv.in_features
            self.head_dim = self.channels // self.heads
            if original.window_size != [8, 8] or self.qkv.bias is None:
                raise ValueError("Swin 尾段窗口与紧凑导出配置不一致")
            cells = torch.arange(64).reshape(8, 8)
            valid = cells[:4, :4].flatten()
            padding = cells[(cells // 8 >= 4) | (cells % 8 >= 4)]
            bias = original.get_relative_position_bias().detach()[0][:, valid]
            self.register_buffer("real_bias", bias[:, :, valid])
            # 48 个零填充位置共享 K/V，仅相对位置偏置不同。
            self.register_buffer("pad_log_mass", torch.logsumexp(bias[:, :, padding], dim=-1, keepdim=True))
            qkv_bias = self.qkv.bias.detach().reshape(3, self.heads, self.head_dim)
            self.register_buffer("pad_key", qkv_bias[1][None, :, None, :].clone())
            self.register_buffer("pad_value", qkv_bias[2][None, :, None, :].clone())

        def forward(self, features):
            batch = features.shape[0]
            qkv = self.qkv(features.reshape(batch, 16, self.channels))
            qkv = qkv.reshape(batch, 16, 3, self.heads, self.head_dim)
            query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            query = query * self.head_dim ** -.5
            real = query.matmul(key.transpose(-2, -1)) + self.real_bias
            pad = (query * self.pad_key).sum(dim=-1, keepdim=True) + self.pad_log_mass
            weights = torch.cat((real, pad), dim=-1).softmax(dim=-1)
            output = weights[..., :16].matmul(value) + weights[..., 16:] * self.pad_value
            return self.proj(output.transpose(1, 2).reshape(batch, 4, 4, self.channels))

    engine = ModelEngine()
    engine.use_swin_onnx = False
    swin = engine._load("swin").model
    image = torch.zeros(1, 1, 128, 128)
    torch.onnx.export(swin, image, directory / "swin_fp32.onnx",
                      input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "glyphs"}, "logits": {0: "glyphs"}},
                      opset_version=17, dynamo=False)
    torch.onnx.export(SwinTail(swin.model).eval(), torch.zeros(1, 4, 4, 768), directory / "swin_tail_fp32.onnx",
                      input_names=["features"], output_names=["logits"],
                      dynamic_axes={"features": {0: "glyphs"}, "logits": {0: "glyphs"}},
                      opset_version=17, dynamo=False)
    for name in ("swin_fp32.onnx", "swin_tail_fp32.onnx"):
        expose_swin_embedding(directory / name)
    # 保留前段输出边界，防止编译器把 4×4 特征图后的窗口注意力融合进 NPU。
    with TemporaryDirectory() as temporary:
        graph = Path(temporary) / "swin_stages.onnx"
        torch.onnx.export(SwinStages(swin.model).eval(), image, graph, input_names=["image"],
                          output_names=[f"s{i}" for i in range(8)], opset_version=17, dynamo=False)
        simplified, valid = simplify(onnx.load(graph))
        if not valid:
            raise RuntimeError("Swin ONNX 静态图验证失败")
        onnx.save(simplified, graph)
        onnx.utils.extract_model(str(graph), str(directory / "swin_backbone.onnx"), ["image"], ["s6"])


def dynamic_trajectory_encoder(encoder):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class DynamicTrajectory(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.encoder = original
            if any(layer.norm_first for layer in self.encoder.encoder.layers):
                raise ValueError("轨迹模型归一化顺序与导出配置不一致")

        @staticmethod
        def attention(layer, x, mask):
            mha = layer.self_attn
            batch, points, channels = x.shape
            heads, depth = mha.num_heads, mha.head_dim
            qkv = F.linear(x, mha.in_proj_weight, mha.in_proj_bias)
            qkv = qkv.reshape(batch, points, 3, heads, depth)
            query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            scores = (query * depth ** -.5).matmul(key.transpose(-2, -1))
            weights = scores.masked_fill(~mask[:, None, None, :], float("-inf")).softmax(dim=-1)
            return mha.out_proj(weights.matmul(value).transpose(1, 2).reshape(batch, points, channels))

        def forward(self, sequence, mask):
            x = self.encoder.input_proj(sequence) + self.encoder.pos_embed[:, :sequence.shape[1]]
            # 显式展开注意力，保持 ONNX 中的有效点数可变。
            for layer in self.encoder.encoder.layers:
                x = layer.norm1(x + self.attention(layer, x, mask))
                x = layer.norm2(x + layer.linear2(layer.activation(layer.linear1(x))))
            x = self.encoder.norm(x)
            return (x * mask.unsqueeze(-1).float()).sum(dim=1) / mask.sum(dim=1, keepdim=True).float().clamp(min=1)

    return DynamicTrajectory(encoder)


def checkpoint_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def export_traj_onnx(directory):
    import torch
    from torch import nn

    sys.path.insert(0, str(ROOT))
    from engine import ModelEngine

    engine = ModelEngine()
    engine.use_traj_onnx = False
    engine.traj_density_override = None
    source = engine._model_path("traj_only")
    if source.name != "traj_only_density_v2.pth":
        raise ValueError("动态轨迹图需要 traj_only_density_v2.pth")
    model = engine._load("traj_only").model

    class TrajClassifier(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.encoder = dynamic_trajectory_encoder(original.encoder)
            self.classifier = original.classifier

        def forward(self, sequence, mask):
            return self.classifier(self.encoder(sequence, mask))

    sequence = torch.zeros(1, 64, 8)
    mask = torch.ones(1, 64, dtype=torch.bool)
    torch.onnx.export(TrajClassifier(model).eval(), (sequence, mask), directory / "traj_only_fp32.onnx",
                      input_names=["sequence", "mask"], output_names=["logits"],
                      dynamic_axes={"sequence": {1: "points"}, "mask": {1: "points"}},
                      opset_version=17, dynamo=False)
    (directory / "traj_only_fp32.json").write_text(
        json.dumps({"checkpoint_sha256": checkpoint_digest(source)}), encoding="utf-8")


def export_compare_onnx(directory):
    import torch
    from torch import nn

    sys.path.insert(0, str(ROOT))
    from engine import ModelEngine

    engine = ModelEngine()
    engine.use_compare_onnx = engine.use_swin_onnx = False

    class StrokeFusion(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.sequence = dynamic_trajectory_encoder(original.seq_encoder)
            self.fusion = original.fusion

        def forward(self, embedding, sequence, mask):
            return self.fusion(torch.cat((embedding, self.sequence(sequence, mask)), dim=1))

    class ViTEmbedding(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, image):
            tokens = self.model._process_input(image)
            cls = self.model.class_token.expand(tokens.shape[0], -1, -1)
            return self.model.encoder(torch.cat((cls, tokens), dim=1))[:, 0]

    swin = engine._load("swin").model.model
    stroke = engine._load("strokeformer").model
    for attr in ("features", "norm"):
        a = getattr(swin, attr).state_dict()
        b = getattr(stroke.img_encoder.swin, attr).state_dict()
        if a.keys() != b.keys() or any(not torch.equal(a[name], b[name]) for name in a):
            raise ValueError("Swin 和 StrokeFormer 的图像编码器权重不同")
    embedding = torch.zeros(1, 768)
    sequence = torch.zeros(1, 64, 8)
    mask = torch.ones(1, 64, dtype=torch.bool)
    torch.onnx.export(StrokeFusion(stroke).eval(), (embedding, sequence, mask), directory / "stroke_fusion_fp32.onnx",
                      input_names=["embedding", "sequence", "mask"], output_names=["logits"],
                      dynamic_axes={"embedding": {0: "glyphs"}, "sequence": {0: "glyphs", 1: "points"},
                                    "mask": {0: "glyphs", 1: "points"}, "logits": {0: "glyphs"}},
                      opset_version=17, dynamo=False)

    vit = engine._load("vit").model.model
    torch.backends.mha.set_fastpath_enabled(False)
    torch.onnx.export(ViTEmbedding(vit).eval(), torch.zeros(1, 1, 128, 128), directory / "vit_embedding.onnx",
                      input_names=["image"], output_names=["embedding"], opset_version=17, dynamo=False)
    torch.onnx.export(vit.heads, embedding, directory / "vit_head_fp32.onnx",
                      input_names=["embedding"], output_names=["logits"],
                      dynamic_axes={"embedding": {0: "glyphs"}, "logits": {0: "glyphs"}},
                      opset_version=17, dynamo=False)
    for name, ids in (("stroke_shared", ("strokeformer", "swin")), ("vit_compare", ("vit",))):
        digests = {model_id: [checkpoint_digest(engine._model_path(model_id))] for model_id in ids}
        (directory / f"{name}.json").write_text(json.dumps(digests, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    steps = {"onnx": export_onnx, "rknn": compile_rknn, "swin-onnx": export_swin_onnx, "traj-onnx": export_traj_onnx,
             "swin-rknn": partial(compile_rknn, names=("swin_backbone",)), "compare-onnx": export_compare_onnx,
             "compare-rknn": partial(compile_rknn, names=("vit_embedding",))}
    parser.add_argument("step", choices=steps)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    steps[args.step](args.directory)
