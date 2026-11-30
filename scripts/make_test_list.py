"""Build the model-test image list: the held-out pool minus the frozen reader-study images.

The 213 reader-study images stay unseen until the reader reference is locked, so they are
excluded here. The list is checked for disjointness (image ID and leakage group) against
every training and model-selection file. Standard library only.

    python scripts/make_test_list.py
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "datasets/derived/unified_coco/v0.1.1"
POOL = REL / "instances_provisional_test.json"
STUDY = ROOT / "datasets/derived/reader_study/v1/study_images.json"
OUT_DIR = ROOT / "datasets/derived/test_sets/v1"
GUARD = [REL / "instances_train_heldout_pixelclean.json", REL / "instances_train_heldout.json",
         REL / "instances_calibration.json", REL / "instances_validation.json",
         ROOT / "datasets/derived/fdi_head/heldout_v0.1.1/instances_train.json",
         ROOT / "datasets/derived/fdi_head/heldout_v0.1.1/instances_validation.json"]
CONDITION_LABELS = ["implant", "restorative_treatment", "fixed_bridge", "crown", "direct_restoration",
                    "root_canal_treatment", "suspected_caries", "suspected_deep_caries",
                    "suspected_periapical_lesion", "impacted"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def state(sup: dict, label: str) -> str:
    if label in sup:
        return sup[label]
    if label in {"suspected_caries", "suspected_deep_caries", "suspected_periapical_lesion", "impacted"}:
        return sup.get("diagnosis_positive", "N")
    return "N"


def main() -> None:
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    study = json.loads(STUDY.read_text(encoding="utf-8"))
    study_ids = {int(s["image_id"]) for s in study}
    study_groups = {s["leakage_group_id"] for s in study}
    images = [im for im in pool["images"] if int(im["id"]) not in study_ids]
    assert len(images) == len(pool["images"]) - len(study_ids), "reader-study IDs missing from pool"
    # Images in the same leakage group as a study image (same radiograph family/patient) are
    # excluded too, so no model sees any version of a study image before the reads.
    same_group = [im for im in images if im["leakage_group_id"] in study_groups]
    images = [im for im in images if im["leakage_group_id"] not in study_groups]

    ids, groups = {int(im["id"]) for im in images}, {im["leakage_group_id"] for im in images}
    guard = {}
    for path in GUARD:
        payload = json.loads(path.read_text(encoding="utf-8"))
        shared_ids = ids & {int(im["id"]) for im in payload["images"]}
        shared_groups = groups & {im.get("leakage_group_id") for im in payload["images"]}
        guard[str(path.relative_to(ROOT)).replace("\\", "/")] = {"shared_image_ids": len(shared_ids),
                                                                  "shared_leakage_groups": len(shared_groups)}
        assert not shared_ids and not shared_groups, f"overlap with {path}"

    cats = {c["id"]: c["name"] for c in pool["categories"]}
    tooth_count, fdi_count = Counter(), Counter()
    for a in pool["annotations"]:
        if a["image_id"] in ids and cats[a["category_id"]] == "tooth_instance":
            tooth_count[a["image_id"]] += 1
            fdi_count[a["image_id"]] += a.get("fdi") is not None
    rows = []
    for im in sorted(images, key=lambda i: (i["dataset_name"], int(i["id"]))):
        sup = im.get("supervision", {}) or {}
        exhaustive = [l for l in CONDITION_LABELS if state(sup, l) == "E"]
        partial = [l for l in CONDITION_LABELS if state(sup, l) == "P"]
        rows.append({"image_id": im["id"], "file_name": im["file_name"], "dataset": im["dataset_name"],
                     "subset": im.get("source_subset"), "leakage_group_id": im.get("leakage_group_id"),
                     "fdi_state": sup.get("fdi_slot", "N"), "numbered_teeth": fdi_count[im["id"]],
                     "chart_eval": sup.get("fdi_slot") == "E" and fdi_count[im["id"]] > 0,
                     "condition_exhaustive": ";".join(exhaustive), "condition_positive_only": ";".join(partial)})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subset = dict(pool)
    subset["images"] = images
    subset["annotations"] = [a for a in pool["annotations"] if a["image_id"] in ids]
    coco_path = OUT_DIR / "instances_test_nonstudy.json"
    coco_path.write_text(json.dumps(subset), encoding="utf-8")
    with (OUT_DIR / "test_nonstudy_images.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_source = Counter(r["dataset"] for r in rows)
    chart = Counter(r["dataset"] for r in rows if r["chart_eval"])
    cond = Counter(r["dataset"] for r in rows if r["condition_exhaustive"])
    manifest = {"created": "2026-10-30", "pool": str(POOL.relative_to(ROOT)).replace("\\", "/"),
                "pool_sha256": sha256(POOL), "study_list_sha256": sha256(STUDY),
                "excluded_reader_study_images": len(study_ids), "excluded_same_group_as_study": len(same_group),
                "excluded_same_group_by_source": dict(Counter(im["dataset_name"] for im in same_group)),
                "test_images": len(rows),
                "by_source": dict(by_source), "chart_eval_images": dict(chart),
                "condition_exhaustive_images": dict(cond), "disjointness": guard,
                "coco_sha256": sha256(coco_path),
                "rule": "Never run any model on the reader-study images before the reader reference is locked."}
    (OUT_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("excluded_same_group_as_study", "excluded_same_group_by_source", "test_images", "by_source", "chart_eval_images",
                                               "condition_exhaustive_images", "disjointness")}, indent=1))


if __name__ == "__main__":
    main()
