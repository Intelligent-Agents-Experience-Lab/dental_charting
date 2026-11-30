"""Build the training data for the published-style numbering baselines: a detector with one class per FDI
position (32 classes), trained on exactly the chart model's training split.

Only exhaustively numbered (E) radiographs are used: in positive-only (P) images, unnumbered teeth would be
taught as background. The DENTEX diagnosis subset is P, as in train_slot_chart.load_images. Implants, pontics,
residual roots and supernumerary teeth carry no FDI class and are left out, as in a 32-class numbering detector.

Writes (default --out datasets/derived/fdi_detector_baseline/v0.1.1):
  instances_train.json, instances_validation.json     COCO, categories fdi_11..fdi_48 (Mask R-CNN baseline)
  yolo/images/{train,val}, yolo/labels/{train,val}, yolo/data.yaml   (YOLO26 baseline; images hard-linked
                                                                     when possible, otherwise copied)
  manifest.json                                       counts and source hashes

    python scripts/prepare_fdi_detector_baseline.py [--no-yolo]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPPER = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]
FDI = UPPER + LOWER
CATEGORIES = [{"id": k, "name": f"fdi_{f}", "supercategory": "tooth"} for k, f in enumerate(FDI, start=1)]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fdi_state(image: dict) -> str:
    state = image.get("supervision", {}).get("fdi_slot", "N")
    subset = str(image.get("source_subset", "")).replace("_", "-")
    if image.get("dataset_name") == "DENTEX" and ("disease" in subset or "diagnosis" in subset):
        state = "P"
    return state


def convert(source: Path) -> tuple[dict, Counter]:
    payload = json.loads(source.read_text(encoding="utf-8"))
    names = {int(c["id"]): c["name"] for c in payload["categories"]}
    images = [im for im in payload["images"] if fdi_state(im) == "E"]
    keep = {int(im["id"]) for im in images}
    stats, annotations = Counter(), []
    for a in payload["annotations"]:
        if int(a["image_id"]) not in keep:
            continue
        name = names[int(a["category_id"])]
        if name != "tooth_instance":
            if name in {"implant", "pontic", "residual_root", "supernumerary_tooth"}:
                stats[f"left_out_{name}"] += 1
            continue
        if a.get("annotation_role", "primary") != "primary" or a.get("iscrowd", 0):
            stats["left_out_nonprimary"] += 1
            continue
        if a.get("fdi") not in FDI:
            stats["left_out_tooth_without_fdi"] += 1
            continue
        x, y, w, h = (float(v) for v in a["bbox"])
        seg = a.get("segmentation") or [[x, y, x + w, y, x + w, y + h, x, y + h]]   # box polygon fallback
        if not a.get("segmentation"):
            stats["box_polygon_fallback"] += 1
        annotations.append({"id": len(annotations) + 1, "image_id": a["image_id"],
                            "category_id": FDI.index(a["fdi"]) + 1, "bbox": [x, y, w, h], "segmentation": seg,
                            "area": float(a.get("area", w * h)), "iscrowd": 0, "fdi": a["fdi"]})
        stats["teeth"] += 1
    stats["images"] = len(images)
    return {"images": images, "annotations": annotations, "categories": CATEGORIES,
            "info": {"source": str(source), "source_sha256": sha256(source),
                     "selection": "fdi_slot E only (DENTEX diagnosis subset is P); tooth_instance with FDI"}}, stats


def link_or_copy(src: Path, dst: Path) -> str:
    if dst.exists():
        return "exists"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def write_yolo(coco: dict, image_root: Path, out: Path, split: str) -> Counter:
    by_image: dict[int, list] = {}
    for a in coco["annotations"]:
        by_image.setdefault(int(a["image_id"]), []).append(a)
    how = Counter()
    for im in coco["images"]:
        src = image_root / Path(im["file_name"])
        stem = f"{im['id']}_{Path(im['file_name']).stem}"
        how[link_or_copy(src, out / "images" / split / f"{stem}{src.suffix}")] += 1
        W, H = float(im["width"]), float(im["height"])
        lines = []
        for a in by_image.get(int(im["id"]), []):
            x, y, w, h = a["bbox"]
            cx, cy = min(max((x + w / 2) / W, 0), 1), min(max((y + h / 2) / H, 0), 1)
            lines.append(f"{a['category_id'] - 1} {cx:.6f} {cy:.6f} {min(w / W, 1):.6f} {min(h / H, 1):.6f}")
        label = out / "labels" / split / f"{stem}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return how


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, default=Path("datasets/derived/fdi_head/heldout_v0.1.1/instances_train.json"))
    parser.add_argument("--validation", type=Path, default=Path("datasets/derived/fdi_head/heldout_v0.1.1/instances_validation.json"))
    parser.add_argument("--image-root", type=Path, default=Path("datasets/derived/unified_coco/v0.1.0"))
    parser.add_argument("--out", type=Path, default=Path("datasets/derived/fdi_detector_baseline/v0.1.1"))
    parser.add_argument("--no-yolo", action="store_true")
    args = parser.parse_args()
    resolve = lambda p: p if p.is_absolute() else ROOT / p
    out, image_root = resolve(args.out), resolve(args.image_root)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"categories": [c["name"] for c in CATEGORIES], "splits": {}}
    for split, source, yolo_split in (("train", resolve(args.train), "train"), ("validation", resolve(args.validation), "val")):
        coco, stats = convert(source)
        (out / f"instances_{split}.json").write_text(json.dumps(coco), encoding="utf-8")
        entry = {"source": str(source), "source_sha256": coco["info"]["source_sha256"], **stats}
        if not args.no_yolo:
            entry["yolo_images"] = dict(write_yolo(coco, image_root, out / "yolo", yolo_split))
        manifest["splits"][split] = entry
        print(split, dict(stats), flush=True)
    if not args.no_yolo:
        names = "\n".join(f"  {k}: {c['name']}" for k, c in enumerate(CATEGORIES))
        (out / "yolo" / "data.yaml").write_text(
            f"path: {(out / 'yolo').as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
