"""Create a pixel-clean held-out training manifest and proposal file.

Excludes the visually matched OralXrays-9 training copy identified by the
reader-study duplicate audit. The source artifacts remain unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IMAGE_ID = 9106
FILE_NAME = "images/oralxrays9_train2017_6030_dd49995782.jpg"
STUDY_ID = "RS192176"
SOURCE_ANNOTATIONS = ROOT / "datasets/derived/unified_coco/v0.1.1/instances_train_heldout.json"
SOURCE_PROPOSALS = ROOT / "outputs/condition_proposals/graph_v1_heldout/train.json"
SCAN_REPORT = ROOT / "datasets/derived/reader_study/v1/pixel_duplicate_check.json"
DEST_ANNOTATIONS = ROOT / "datasets/derived/unified_coco/v0.1.1/instances_train_heldout_pixelclean.json"
DEST_PROPOSALS = ROOT / "outputs/condition_proposals/graph_v1_heldout/train_pixelclean.json"
REVIEW_RECORD = ROOT / "datasets/derived/reader_study/v1/pixel_duplicate_visual_review.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    report = json.loads(SCAN_REPORT.read_text(encoding="utf-8"))
    if report["exact_hash_matches"] or report["flagged"]:
        raise SystemExit("Refusing exclusion workflow: exact or >=0.90 matches require protocol review.")
    review_rows = {row["study_id"]: row for row in report["review"]}
    duplicate = review_rows.get(STUDY_ID)
    if not duplicate or duplicate["best_match"]["file_name"] != FILE_NAME:
        raise SystemExit("Expected reader-study/training pair is absent from the duplicate-review report.")
    if duplicate["best_match"]["image_id"] != IMAGE_ID:
        raise SystemExit("Training image ID does not match the reviewed pair.")

    source_payload = json.loads(SOURCE_ANNOTATIONS.read_text(encoding="utf-8"))
    source_hash = sha256(SOURCE_ANNOTATIONS)
    matched = [image for image in source_payload["images"] if int(image["id"]) == IMAGE_ID]
    if len(matched) != 1 or matched[0]["file_name"] != FILE_NAME:
        raise SystemExit("Expected training image is absent or ambiguous in the source manifest.")
    cleaned = dict(source_payload)
    cleaned["images"] = [image for image in source_payload["images"] if int(image["id"]) != IMAGE_ID]
    cleaned["annotations"] = [ann for ann in source_payload["annotations"] if int(ann["image_id"]) != IMAGE_ID]
    DEST_ANNOTATIONS.write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")
    clean_hash = sha256(DEST_ANNOTATIONS)

    proposal_payload = json.loads(SOURCE_PROPOSALS.read_text(encoding="utf-8"))
    proposal_payload["images"] = dict(proposal_payload["images"])
    removed_proposals = proposal_payload["images"].pop(str(IMAGE_ID), [])
    proposal_payload["source_annotations_sha256"] = source_hash
    proposal_payload["annotations_sha256"] = clean_hash
    proposal_payload["pixel_duplicate_exclusion"] = {
        "image_id": IMAGE_ID,
        "file_name": FILE_NAME,
        "study_id": STUDY_ID,
        "removed_proposals": len(removed_proposals),
    }
    DEST_PROPOSALS.write_text(json.dumps(proposal_payload, indent=2) + "\n", encoding="utf-8")

    decisions = []
    for row in report["review"]:
        match = row["best_match"]
        if row["study_id"] == STUDY_ID and match["image_id"] == IMAGE_ID:
            decisions.append({
                "study_id": row["study_id"], "best_match_file": match["file_name"],
                "best_match_image_id": match["image_id"], "correlation": row["best_correlation"],
                "mirrored": match["mirrored"], "decision": "duplicate_excluded_from_training",
                "rationale": "Side-by-side comparison showed the same full panoramic radiograph and matching patient-specific dental/restoration landmarks under different filenames and compression.",
            })
        else:
            decisions.append({
                "study_id": row["study_id"], "best_match_file": match["file_name"],
                "best_match_image_id": match["image_id"], "correlation": row["best_correlation"],
                "mirrored": match["mirrored"], "decision": "visually_distinct_retain_training_image",
                "rationale": "Side-by-side comparison showed different dental anatomy and image-specific features; no duplicate was identified.",
            })
    REVIEW_RECORD.write_text(json.dumps({
        "reviewed_at": "2026-10-29",
        "review_method": "Side-by-side visual review of each 0.75-0.90 high-pass-thumbnail-correlation pair.",
        "scan_report": str(SCAN_REPORT.relative_to(ROOT)),
        "exclusion": {"source_annotations": str(SOURCE_ANNOTATIONS.relative_to(ROOT)),
                      "source_annotations_sha256": source_hash,
                      "clean_annotations": str(DEST_ANNOTATIONS.relative_to(ROOT)),
                      "clean_annotations_sha256": clean_hash,
                      "image_id": IMAGE_ID, "file_name": FILE_NAME,
                      "removed_annotation_count": len(source_payload["annotations"]) - len(cleaned["annotations"])},
        "decisions": decisions,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "clean_annotations": str(DEST_ANNOTATIONS),
        "clean_annotations_sha256": clean_hash,
        "removed_image_id": IMAGE_ID,
        "removed_annotation_count": len(source_payload["annotations"]) - len(cleaned["annotations"]),
        "removed_proposals": len(removed_proposals),
        "review_record": str(REVIEW_RECORD),
    }, indent=2))


if __name__ == "__main__":
    main()
