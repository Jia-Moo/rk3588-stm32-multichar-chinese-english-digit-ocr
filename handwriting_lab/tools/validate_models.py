"""逐个执行正式模型；可在只读旧环境中核对迁移前后的汉字输出。"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import ModelEngine
from preprocessing import digit28, points_from_strokes, render_single
from tests.fixtures import LETTER_A, LETTER_a, MULTI, TEN, ZERO


def softmax(values):
    shifted = values - np.max(values)
    result = np.exp(shifted)
    return result / result.sum()


def direct_small_model(model_id, strokes, directory):
    x = digit28(strokes).astype(np.float32).reshape(784) / 255.0
    path = directory / {"perceptron": "perceptron_weights.npz", "fnn": "fnn_weights.npz",
                        "emnist": "emnist_weights.npz"}[model_id]
    with np.load(path) as weights:
        if model_id == "perceptron":
            logits = weights["W"] @ x + weights["b"]
        else:
            b1, b2 = ("B1", "B2") if model_id == "emnist" else ("b1", "b2")
            logits = weights["W2"] @ np.maximum(0, weights["W1"] @ x + weights[b1]) + weights[b2]
    probabilities = softmax(logits)
    labels = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    ids = np.argsort(-probabilities, kind="stable")[:5]
    return [{"char": labels[int(index)], "score": float(probabilities[index])} for index in ids]


def compare_candidates(actual, expected, tolerance=2e-5):
    if [item["char"] for item in actual] != [item["char"] for item in expected]:
        return {"passed": False, "reason": "候选顺序或字符映射不同",
                "actual": actual, "expected": expected}
    difference = max((abs(a["score"] - e["score"]) for a, e in zip(actual, expected)), default=0.0)
    return {"passed": difference <= tolerance, "max_probability_difference": difference}


def original_hanzi_baseline(original_root, original_python):
    """原目录仅用-B进程读模型；JSON走stdin，不生成原项目缓存或调试图。"""
    import cv2
    image = cv2.GaussianBlur(render_single(TEN).astype(np.float32), (3, 3), sigmaX=0.5)
    payload = {"root": str(original_root), "image": image.tolist(),
               "points": points_from_strokes(TEN)}
    script = r'''
import gc,json,sys
from pathlib import Path
import numpy as np, torch
payload=json.load(sys.stdin)
base=Path(payload['root'])/'System_PC'
sys.path.insert(0,str(base/'qt_host'))
from hanzi_model import HanziRecognizer,points_to_seq_features
torch.set_num_threads(4)
image=np.array(payload['image'],dtype=np.float32)
features,mask,_=points_to_seq_features(payload['points'])
paths={'resnet18':'model_data/hanzi_resnet18.pth','vit':'model_data_vit/hanzi_vit.pth',
       'swin':'model_data/hanzi_swin.pth','strokeformer':'model_data/strokeformer.pth',
       'traj_only':'model_data/traj_only.pth'}
out={}
for model_id,relative in paths.items():
    recognizer=HanziRecognizer(str(base/relative),str(base/'olhwdb_processed/label_map.json'))
    if model_id in ('strokeformer','traj_only'):
        _,chars,probs=recognizer.predict_with_traj(image,features,mask)
    else:
        _,chars,probs=recognizer.predict(image)
    out[model_id]=[{'char':c,'score':float(p)} for c,p in zip(chars,probs)]
    del recognizer
    gc.collect()
print('VALIDATION_JSON:'+json.dumps(out,ensure_ascii=False))
'''
    completed = subprocess.run([str(original_python), "-B", "-X", "utf8", "-c", script],
                               input=json.dumps(payload, ensure_ascii=False), encoding="utf-8",
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
                               cwd=ROOT, timeout=180)
    line = next(line for line in completed.stdout.splitlines() if line.startswith("VALIDATION_JSON:"))
    return json.loads(line.removeprefix("VALIDATION_JSON:"))


def run(original_root=None, original_python=None):
    engine = ModelEngine()
    cases = [("digit", "knn", ZERO, "人工椭圆0"),
             ("digit", "perceptron", ZERO, "人工椭圆0"),
             ("digit", "fnn", ZERO, "人工椭圆0"),
             ("character", "emnist", LETTER_A, "人工大写A"),
             *[("hanzi", name, TEN, "人工十字轨迹")
               for name in ("resnet18", "vit", "swin", "strokeformer", "traj_only")],
             ("multi", "yolo_swin", MULTI, "人工十中王三字轨迹")]
    report = {"created_at": datetime.now().astimezone().isoformat(),
              "note": "人工轨迹用于运行与迁移检查，不是准确率基准；首选结果如实记录。",
              "models": [], "parity": {}, "passed": True}
    hanzi_candidates = {}
    for mode, model_id, strokes, fixture in cases:
        started = time.perf_counter()
        try:
            first = engine.recognize(mode, model_id, strokes)[0]
            if first.get("error"):
                raise RuntimeError(first["error"])
            warm = engine.recognize(mode, model_id, strokes)[0]
            if warm.get("error"):
                raise RuntimeError(warm["error"])
            if mode != "multi":
                candidates = warm["candidates"]
                assert candidates and len(candidates) <= 5
                assert all(isinstance(c["char"], str) and c["char"] for c in candidates)
                assert all(0 <= c["score"] <= 1 for c in candidates)
                assert len({c["char"] for c in candidates}) == len(candidates)
                assert warm["preview"].startswith("data:image/png;base64,")
                if model_id == "knn":
                    assert len(warm["neighbors"]) == 3
                    assert sum(c.get("votes", 0) for c in candidates) == 3
                if mode == "hanzi":
                    hanzi_candidates[model_id] = candidates
                if model_id in ("perceptron", "fnn", "emnist"):
                    weights_dir = original_root / "System_PC" / "model_data" if original_root else ROOT / "models"
                    parity = compare_candidates(candidates, direct_small_model(model_id, strokes, weights_dir))
                    report["parity"][model_id] = parity
                    report["passed"] &= parity["passed"]
            else:
                assert len(warm.get("items", [])) <= 6
                assert warm["boxes_preview"].startswith("data:image/png;base64,")
            report["models"].append({"id": model_id, "mode": mode, "fixture": fixture,
                                      "passed": True, "text": warm.get("text", ""),
                                      "candidates": warm.get("candidates", []),
                                      "warm_time_ms": warm["time_ms"],
                                      "total_check_ms": round((time.perf_counter() - started) * 1000, 2),
                                      "items": warm.get("items", [])})
            print(f"{model_id}: OK → {warm.get('text', '')!r}, warm {warm['time_ms']} ms", flush=True)
        except Exception as error:
            report["passed"] = False
            report["models"].append({"id": model_id, "mode": mode, "passed": False,
                                      "error": f"{type(error).__name__}: {error}"})
            print(f"{model_id}: FAILED: {type(error).__name__}: {error}", flush=True)
    # 大小写路径用相同EMNIST模型，不筛选类别，也不额外旋转网页手写输入。
    lower = engine.recognize("character", "emnist", LETTER_a)[0]
    report["lowercase_path"] = {"text": lower.get("text"), "candidates": lower.get("candidates", []),
                                  "note": "输入为人工小写a，候选为完整62类输出，不以人工轨迹计算识别率。"}
    if original_root:
        baseline = original_hanzi_baseline(original_root, original_python or
                                           original_root / "System_PC/venv/Scripts/python.exe")
        for model_id, expected in baseline.items():
            parity = compare_candidates(hanzi_candidates.get(model_id, []), expected)
            report["parity"][model_id] = parity
            report["passed"] &= parity["passed"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, help="可选旧项目目录，只读核对迁移前输出")
    parser.add_argument("--original-python", type=Path, help="旧项目已安装依赖的Python路径")
    parser.add_argument("--out", type=Path, default=ROOT / "runtime" / "model_validation.json")
    args = parser.parse_args()
    report = run(args.original_root, args.original_python)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Report:", args.out)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
