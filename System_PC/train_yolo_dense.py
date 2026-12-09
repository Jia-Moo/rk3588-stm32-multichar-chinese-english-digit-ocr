"""使用密集和连笔字框数据微调 YOLO26n。"""
import argparse
import os
from pathlib import Path

PC = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PC / "yolo_hanzi_dense_dataset")
    parser.add_argument("--output", type=Path, default=PC / "model_data_yolo_dense")
    parser.add_argument("--source", type=Path, default=PC / "yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    data = args.dataset / "data.yaml"
    if not (args.dataset / "dataset_manifest.json").is_file() or not data.is_file():
        raise SystemExit("请先生成完整训练数据集。")
    run = args.output / "train"
    last = run / "weights/last.pt"
    config = args.output / ".ultralytics"
    config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch
    from ultralytics import YOLO, settings

    if not torch.cuda.is_available():
        raise SystemExit("请使用有 CUDA 的 Python 环境。")
    settings.update({"tensorboard": True, "sync": False})
    if args.resume:
        if not last.is_file():
            raise SystemExit("缺少可恢复的 last.pt。")
        YOLO(str(last)).train(resume=True, device=0)
        return
    if last.exists():
        raise SystemExit("训练目录已有权重，使用 --resume 或新的 --output。")
    YOLO(str(args.source.resolve())).train(
        data=str(data.resolve()), project=str(args.output.resolve()), name="train", exist_ok=True,
        device=0, imgsz=640, rect=True, batch=args.batch, workers=args.workers,
        epochs=args.epochs, patience=8, save_period=4, optimizer="AdamW", lr0=args.lr,
        cos_lr=True, warmup_epochs=1, amp=True, seed=107, deterministic=False,
        mosaic=0., mixup=0., copy_paste=0., fliplr=0., flipud=0., hsv_h=0., hsv_s=0., hsv_v=0.,
        translate=0., scale=0., erasing=0., plots=False,
    )


if __name__ == "__main__":
    main()
