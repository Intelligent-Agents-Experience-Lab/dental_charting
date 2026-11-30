"""Run a trained detector over every image of an annotation file and write a detector-only COCO file.

The output lists every image (also those with zero detections), the detector's categories, and one annotation
per detection with its score. Reference labels are never read beyond the image list. Detections are kept down
to --min-score (default 0.05); the operating threshold is chosen later, on the selection set only
(scripts/evaluate_detector_charts.py).

Backends:
  maskrcnn  a checkpoint from scripts/train_segmenter.py (structure detector or the 32-class FDI baseline)
  yolo      an Ultralytics YOLO26 weights file (the 32-class FDI baseline); needs `pip install ultralytics`

    python scripts/detect_chart_sets.py --backend maskrcnn \
        --checkpoint outputs/checkpoints/segmenter/b2_maskrcnn_r50_structure_heldout/epoch_030.pt \
        --annotations datasets/derived/test_sets/v1/instances_test_chart.json \
        --image-root datasets/derived/unified_coco/v0.1.0 \
        --output outputs/detector_charts/structure/test265.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class MaskRCNNBackend:
    def __init__(self, checkpoint: Path, device: torch.device, max_side: int | None):
        from opg_radchart.models.segmenter import build_maskrcnn
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.class_names = list(state["class_names"])
        self.model = build_maskrcnn(len(self.class_names), pretrained=False)
        self.model.load_state_dict(state["model"])
        self.model.to(device).eval()
        self.device = device
        self.max_side = max_side or int(state.get("config", {}).get("data", {}).get("max_side", 1536))
        self.names = self.class_names[1:]                       # index 0 is background

    @torch.inference_mode()
    def __call__(self, image: Image.Image, min_score: float) -> list[tuple[str, float, list[float]]]:
        from torchvision.transforms.functional import pil_to_tensor, resize
        tensor = pil_to_tensor(image).float().div_(255.0)
        h, w = tensor.shape[-2:]
        scale = min(1.0, self.max_side / max(w, h))
        if scale < 1:
            tensor = resize(tensor, [round(h * scale), round(w * scale)], antialias=True)
        out = self.model([tensor.to(self.device)])[0]
        rows = []
        for box, label, score in zip(out["boxes"].cpu(), out["labels"].cpu(), out["scores"].cpu()):
            if float(score) < min_score:
                continue
            x1, y1, x2, y2 = (float(v) / scale for v in box)
            rows.append((self.class_names[int(label)], float(score), [x1, y1, x2 - x1, y2 - y1]))
        return rows


class YOLOBackend:
    def __init__(self, weights: Path, device: torch.device, imgsz: int):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.names = [self.model.names[k] for k in sorted(self.model.names)]
        self.device, self.imgsz = device, imgsz

    def __call__(self, image: Image.Image, min_score: float):
        res = self.model.predict(image, imgsz=self.imgsz, conf=min_score, iou=0.7, max_det=100, verbose=False,
                                 device=0 if self.device.type == "cuda" else "cpu")[0]
        rows = []
        for (x1, y1, x2, y2), c, s in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.cls.cpu().tolist(),
                                          res.boxes.conf.cpu().tolist()):
            rows.append((self.model.names[int(c)], float(s), [x1, y1, x2 - x1, y2 - y1]))
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["maskrcnn", "yolo"], default="maskrcnn")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-score", type=float, default=0.05)
    parser.add_argument("--max-side", type=int, help="Mask R-CNN resize (default: the checkpoint's training value)")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO inference size")
    parser.add_argument("--fdi-state", help="only images with this FDI supervision state (e.g. E for the selection set)")
    parser.add_argument("--limit", type=int, help="first N images only (smoke tests)")
    args = parser.parse_args()
    resolve = lambda p: p if p.is_absolute() else ROOT / p
    checkpoint, annotations, image_root, output = map(resolve, (args.checkpoint, args.annotations, args.image_root, args.output))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = json.loads(annotations.read_text(encoding="utf-8"))
    images = payload["images"]
    if args.fdi_state:
        images = [im for im in images if im.get("supervision", {}).get("fdi_slot") == args.fdi_state]
    images = images[: args.limit] if args.limit else images
    backend = (MaskRCNNBackend(checkpoint, device, args.max_side) if args.backend == "maskrcnn"
               else YOLOBackend(checkpoint, device, args.imgsz))
    categories = [{"id": k, "name": n} for k, n in enumerate(backend.names, start=1)]
    cat_id = {c["name"]: c["id"] for c in categories}
    annotations_out, start = [], time.time()
    for n, record in enumerate(images, 1):
        with Image.open(image_root / Path(record["file_name"])) as opened:
            image = opened.convert("RGB")
        for name, score, (x, y, w, h) in backend(image, args.min_score):
            if w <= 0 or h <= 0:
                continue
            annotations_out.append({"id": len(annotations_out) + 1, "image_id": record["id"], "category_id": cat_id[name],
                                    "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                                    "score": round(score, 6), "area": round(w * h, 2), "iscrowd": 0})
        if n == 1 or n % 25 == 0 or n == len(images):
            print(f"processed={n}/{len(images)} detections={len(annotations_out)} "
                  f"elapsed={time.time() - start:.0f}s", flush=True)
    result = {"info": {"backend": args.backend, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                       "annotations": str(annotations), "annotations_sha256": sha256(annotations),
                       "min_score": args.min_score, "max_side": getattr(backend, "max_side", None),
                       "imgsz": args.imgsz if args.backend == "yolo" else None, "device": str(device),
                       "generator_sha256": sha256(Path(__file__)), "limit": args.limit, "fdi_state": args.fdi_state},
              "images": [{"id": im["id"], "file_name": im["file_name"], "width": im.get("width"),
                          "height": im.get("height")} for im in images],
              "categories": categories, "annotations": annotations_out}
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    tmp.replace(output)
    print(f"output={output}")


if __name__ == "__main__":
    main()
