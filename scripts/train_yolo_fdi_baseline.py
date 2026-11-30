"""Train the YOLO26 32-class FDI numbering baseline (needs `pip install ultralytics`).

Data: datasets/derived/fdi_detector_baseline/v0.1.1/yolo (scripts/prepare_fdi_detector_baseline.py), i.e. the
chart model's training split (E radiographs) and its validation split for Ultralytics' best-epoch choice.
Settings fixed in advance: COCO-pretrained YOLO26m, 1280 px, 100 epochs, seed 20260908, and no augmentation that
changes left-right identity or arch context (fliplr 0, mosaic 0, mixup 0); other augmentations at their defaults.

    python scripts/train_yolo_fdi_baseline.py [--model yolo26m.pt] [--batch 8] [--device 0]
Weights end up in outputs/checkpoints/yolo/fdi32_yolo26m/weights/best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/derived/fdi_detector_baseline/v0.1.1/yolo/data.yaml")
    parser.add_argument("--model", default="yolo26m.pt")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", type=Path, default=ROOT / "outputs/checkpoints/yolo")
    parser.add_argument("--name", default="fdi32_yolo26m")
    args = parser.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(data=str(args.data), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, device=args.device,
                workers=args.workers, project=str(args.project.resolve()), name=args.name, exist_ok=True, seed=20260908,
                deterministic=True, fliplr=0.0, flipud=0.0, mosaic=0.0, mixup=0.0, close_mosaic=0, plots=False)
    print(f"weights={args.project.resolve() / args.name / 'weights'}")


if __name__ == "__main__":
    main()
