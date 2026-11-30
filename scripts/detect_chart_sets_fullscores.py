"""Like detect_chart_sets.py, but every detection also stores the detector's full 32-class score vector.

Added for the second review (Issue D): the earlier decoding experiment only had each box's top class and score.

  maskrcnn  The kept boxes (after torchvision's per-class NMS and score threshold, exactly as before) are passed
            once more through the trained box head (RoIAlign -> box head -> class logits) and the softmax over
            the 32 FDI classes (background removed, renormalised) is stored. The box, label and score are the
            unchanged torchvision outputs.
  yolo      YOLO26 is NMS-free: its one-to-one head scores every anchor for every class (independent sigmoids) and
            keeps the top (anchor, class) pairs. We wrap the head's postprocess to also keep, for each output row,
            the anchor's full 32 sigmoid scores. Boxes, labels and scores are the unchanged Ultralytics outputs.

Output: the same COCO detection format as detect_chart_sets.py plus "class_scores" (32 floats, in the order of
"categories") on every annotation. A consistency check compares the top class and score with the earlier file
when --compare is given.

    python scripts/detect_chart_sets_fullscores.py --backend yolo \
        --checkpoint outputs/checkpoints/yolo/fdi32_yolo26m/weights/best.pt --imgsz 1280 \
        --annotations datasets/derived/test_sets/v1/instances_test_chart.json \
        --image-root datasets/derived/unified_coco/v0.1.0 \
        --output outputs/detector_charts/fdi_yolo26_full/test265.json \
        --compare outputs/detector_charts/fdi_yolo26/test265.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from detect_chart_sets import MaskRCNNBackend, sha256  # noqa: E402


class MaskRCNNFull(MaskRCNNBackend):
    @torch.inference_mode()
    def __call__(self, image: Image.Image, min_score: float):
        from torchvision.transforms.functional import pil_to_tensor, resize
        tensor = pil_to_tensor(image).float().div_(255.0)
        h, w = tensor.shape[-2:]
        scale = min(1.0, self.max_side / max(w, h))
        if scale < 1:
            tensor = resize(tensor, [round(h * scale), round(w * scale)], antialias=True)
        x = tensor.to(self.device)
        m = self.model
        out = m([x])[0]
        keep = out["scores"] >= min_score
        boxes, labels, scores = out["boxes"][keep], out["labels"][keep], out["scores"][keep]
        rows = []
        if len(boxes):
            images, _ = m.transform([x])
            features = m.backbone(images.tensors)
            th, tw = images.image_sizes[0]
            sy, sx = th / x.shape[-2], tw / x.shape[-1]
            bt = boxes * torch.tensor([sx, sy, sx, sy], device=boxes.device)
            pooled = m.roi_heads.box_roi_pool(features, [bt], images.image_sizes)
            logits, _ = m.roi_heads.box_predictor(m.roi_heads.box_head(pooled))
            probs = logits.softmax(-1)[:, 1:]                      # drop background
            probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-12)
            for box, label, score, p in zip(boxes.cpu(), labels.cpu(), scores.cpu(), probs.cpu()):
                x1, y1, x2, y2 = (float(v) / scale for v in box)
                rows.append((self.class_names[int(label)], float(score), [x1, y1, x2 - x1, y2 - y1], [float(v) for v in p]))
        return rows


class YOLOFull:
    def __init__(self, weights: Path, device: torch.device, imgsz: int):
        from ultralytics import YOLO
        from ultralytics.nn.modules import head as H
        self.model = YOLO(str(weights))
        self.names = [self.model.names[k] for k in sorted(self.model.names)]
        self.device, self.imgsz = device, imgsz
        self.stash = {}
        stash = self.stash
        original = H.Detect.postprocess

        def postprocess(head, preds):
            out = original(head, preds)
            boxes, scores = preds.split([4, head.nc], dim=-1)
            _, _, idx = head.get_topk_index(scores, head.max_det)
            stash["full"] = scores.gather(1, idx.repeat(1, 1, head.nc)).detach().cpu()
            stash["conf"] = out[..., 4].detach().cpu()
            return out

        H.Detect.postprocess = postprocess

    def __call__(self, image: Image.Image, min_score: float):
        self.stash.clear()
        res = self.model.predict(image, imgsz=self.imgsz, conf=min_score, iou=0.7, max_det=100, verbose=False,
                                 device=0 if self.device.type == "cuda" else "cpu")[0]
        if "full" not in self.stash:
            raise RuntimeError("YOLO head postprocess was not called: this model is not end-to-end (NMS-free)")
        conf, full = self.stash["conf"][0], self.stash["full"][0]
        rows_idx = torch.nonzero(conf > min_score).flatten()[:100]   # Ultralytics end2end filter: conf > t, first max_det
        xyxy, cls, sc = (res.boxes.xyxy.cpu(), res.boxes.cls.cpu(), res.boxes.conf.cpu())
        if len(rows_idx) != len(sc) or (len(sc) and float((conf[rows_idx] - sc).abs().max()) > 1e-5):
            raise RuntimeError("could not align YOLO outputs with the stored class scores")
        rows = []
        for (x1, y1, x2, y2), c, s, r in zip(xyxy.tolist(), cls.tolist(), sc.tolist(), rows_idx.tolist()):
            p = full[r]                                               # c need not be this anchor's top class
            rows.append((self.model.names[int(c)], float(s), [x1, y1, x2 - x1, y2 - y1], [float(v) for v in p]))
        return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["maskrcnn", "yolo"], required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--compare", type=Path, help="earlier detection file of the same detector: top class/score must agree")
    ap.add_argument("--min-score", type=float, default=0.05)
    ap.add_argument("--max-side", type=int)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--fdi-state")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    res = lambda p: p if p is None or p.is_absolute() else ROOT / p
    ckpt, ann, root, out, cmp = map(res, (a.checkpoint, a.annotations, a.image_root, a.output, a.compare))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = json.loads(ann.read_text(encoding="utf-8"))["images"]
    if a.fdi_state:
        images = [im for im in images if im.get("supervision", {}).get("fdi_slot") == a.fdi_state]
    images = images[: a.limit] if a.limit else images
    backend = MaskRCNNFull(ckpt, device, a.max_side) if a.backend == "maskrcnn" else YOLOFull(ckpt, device, a.imgsz)
    cats = [{"id": k, "name": n} for k, n in enumerate(backend.names, start=1)]
    cid = {c["name"]: c["id"] for c in cats}
    anns, t0 = [], time.time()
    for n, rec in enumerate(images, 1):
        with Image.open(root / Path(rec["file_name"])) as im:
            img = im.convert("RGB")
        for name, score, (x, y, w, h), p in backend(img, a.min_score):
            if w <= 0 or h <= 0:
                continue
            anns.append({"id": len(anns) + 1, "image_id": rec["id"], "category_id": cid[name],
                         "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)], "score": round(score, 6),
                         "area": round(w * h, 2), "iscrowd": 0, "class_scores": [round(v, 6) for v in p]})
        if n == 1 or n % 25 == 0 or n == len(images):
            print(f"processed={n}/{len(images)} detections={len(anns)} elapsed={time.time() - t0:.0f}s", flush=True)
    check = None
    if cmp and cmp.exists():
        old = json.loads(cmp.read_text(encoding="utf-8"))
        key = lambda d: (d["image_id"], d["category_id"], round(d["score"], 4))
        A, B = sorted(map(key, anns)), sorted(map(key, old["annotations"]))
        check = {"n_new": len(A), "n_old": len(B), "identical_top_class_and_score": A == B}
        print("compare with earlier file:", check, flush=True)
    result = {"info": {"backend": a.backend, "checkpoint": str(ckpt), "checkpoint_sha256": sha256(ckpt),
                       "annotations": str(ann), "annotations_sha256": sha256(ann), "min_score": a.min_score,
                       "imgsz": a.imgsz if a.backend == "yolo" else None, "device": str(device),
                       "generator_sha256": sha256(Path(__file__)), "class_scores": "full 32-class vector per box",
                       "compare": check, "limit": a.limit, "fdi_state": a.fdi_state},
              "images": [{"id": im["id"], "file_name": im["file_name"], "width": im.get("width"), "height": im.get("height")}
                         for im in images],
              "categories": cats, "annotations": anns}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    tmp.replace(out)
    print(f"output={out}")


if __name__ == "__main__":
    main()
