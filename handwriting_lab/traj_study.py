"""Paired TrajOnly evaluation on labeled handwriting from the web canvas."""
from pathlib import Path
import json

import numpy as np

from preprocessing import trajectory_features


PROMPTS = tuple("永天地人水火山川明林国学习语写手识别谢想爱风雨家")
ROOT = Path(__file__).resolve().parent / "runtime/traj_study"


def read_samples(room_id):
    path = ROOT / f"{room_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def progress(samples):
    count = len(samples)
    return {"count": count, "total": len(PROMPTS),
            "next": PROMPTS[count] if count < len(PROMPTS) else None}


def save_sample(room_id, index, strokes):
    samples = read_samples(room_id)
    if index != len(samples) or index >= len(PROMPTS):
        return progress(samples), False
    samples.append({"label": PROMPTS[index], "strokes": strokes})
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"{room_id}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(samples, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    return progress(samples), True


def equal_spacing(features, length):
    """Preserve the normalized coordinate frame, stroke boundaries and point counts."""
    result = features.copy()
    starts = np.flatnonzero(features[:length, 5])
    for start, stop in zip(starts, [*starts[1:], length]):
        xy = features[start:stop, :2]
        if len(xy) < 3:
            continue
        distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1), dtype=np.float64)]
        if distances[-1] == 0:
            continue
        unique, indices = np.unique(distances, return_index=True)
        grid = np.linspace(0, unique[-1], len(xy))
        for axis in range(2):
            result[start:stop, axis] = np.interp(grid, unique, xy[indices, axis])
    result[1:length, 2:4] = np.diff(result[:length, :2], axis=0)
    return result


def evaluate(engine, samples):
    model = engine._load("traj_only")
    rows = []
    for sample in samples:
        features, mask, length = trajectory_features(sample["strokes"])
        adjusted = equal_spacing(features, length)
        _, raw, _ = model.predict_with_traj(None, features, mask, top_k=5)
        _, spaced, _ = model.predict_with_traj(None, adjusted, mask, top_k=5)
        if not raw or not spaced:
            raise RuntimeError("TrajOnly 未返回候选。")
        rows.append({"label": sample["label"], "raw": raw, "spaced": spaced, "points": length})
    return {
        "n": len(rows),
        "raw_top1": sum(r["raw"][0] == r["label"] for r in rows),
        "spaced_top1": sum(r["spaced"][0] == r["label"] for r in rows),
        "raw_top5": sum(r["label"] in r["raw"] for r in rows),
        "spaced_top5": sum(r["label"] in r["spaced"] for r in rows),
        "rescued": sum(r["raw"][0] != r["label"] == r["spaced"][0] for r in rows),
        "lost": sum(r["spaced"][0] != r["label"] == r["raw"][0] for r in rows),
        "rows": rows,
    }
