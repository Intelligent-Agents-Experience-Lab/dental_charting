"""Structure-detector training set restricted to radiographs with every tooth boxed (E).

Filters instances_train_heldout.json (so the held-out guarantees are unchanged) to the sources whose tooth boxes
are exhaustive: AKUDENTAL, Dual-labeled, HITL and DENTEX quadrant_enumeration. Drops OralXrays-9 and the other
DENTEX subsets, whose images box only some teeth (about 4-10 per image) and taught the detector to leave teeth out.

    python scripts/make_structure_train_exhaustive.py
"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "datasets/derived/unified_coco/v0.1.0"


def exhaustive(image):
    if image["supervision"].get("tooth_instance") == "E":
        return True
    return image["dataset_name"] == "DENTEX" and image["source_subset"] == "quadrant_enumeration"


def main():
    data = json.loads((ROOT / "instances_train_heldout.json").read_text())
    keep = {i["id"] for i in data["images"] if exhaustive(i)}
    data["images"] = [i for i in data["images"] if i["id"] in keep]
    data["annotations"] = [a for a in data["annotations"] if a["image_id"] in keep]
    out = ROOT / "instances_train_heldout_exhaustive.json"
    out.write_text(json.dumps(data))
    counts = collections.Counter(i["dataset_name"] for i in data["images"])
    print(f"images={len(data['images'])} annotations={len(data['annotations'])} {dict(counts)} -> {out}")


if __name__ == "__main__":
    main()
