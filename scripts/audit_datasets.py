#!/usr/bin/env python3
"""Non-destructive audit of the local OPG-RadChart dataset intake area."""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".dcm"}
ARCHIVE_SUFFIXES = {".zip"}


@dataclass(frozen=True)
class PartialDownload:
    path: str
    size_bytes: int
    modified_utc: str
    age_minutes: float
    state: str


def utc_iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def find_files(root: Path, suffixes: Iterable[str]) -> list[Path]:
    wanted = {suffix.lower() for suffix in suffixes}
    return sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in wanted
    )


def audit_partial_downloads(root: Path, active_window_minutes: float = 10.0) -> list[PartialDownload]:
    now = datetime.now(tz=timezone.utc).timestamp()
    results: list[PartialDownload] = []
    for path in sorted(root.rglob("*.crdownload")):
        stat = path.stat()
        age_minutes = max(0.0, (now - stat.st_mtime) / 60.0)
        results.append(
            PartialDownload(
                path=relative(path, root),
                size_bytes=stat.st_size,
                modified_utc=utc_iso(stat.st_mtime),
                age_minutes=round(age_minutes, 2),
                state="active_or_recent" if age_minutes <= active_window_minutes else "stalled_or_paused",
            )
        )
    return results


def audit_zip(path: Path, root: Path, full_test: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": relative(path, root),
        "size_bytes": path.stat().st_size,
        "status": "unknown",
        "integrity_level": "central_directory",
    }
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            result["entries"] = len(infos)
            result["declared_uncompressed_bytes"] = sum(info.file_size for info in infos)
            result["encrypted_entries"] = sum(bool(info.flag_bits & 0x1) for info in infos)
            result["suffix_counts"] = dict(
                sorted(Counter(Path(info.filename).suffix.lower() or "<none>" for info in infos).items())
            )
            if full_test:
                result["integrity_level"] = "full_crc"
                bad_member = archive.testzip()
                result["status"] = "ok" if bad_member is None else "crc_failure"
                if bad_member is not None:
                    result["bad_member"] = bad_member
            else:
                result["status"] = "ok"
    except (OSError, zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def matching_stems(image_dir: Path, label_dir: Path) -> dict[str, Any]:
    image_paths = find_files(image_dir, IMAGE_SUFFIXES) if image_dir.exists() else []
    label_paths = sorted(label_dir.rglob("*.json")) if label_dir.exists() else []
    image_stems = {path.stem for path in image_paths}
    label_stems = {path.stem for path in label_paths}
    return {
        "images": len(image_paths),
        "json_labels": len(label_paths),
        "matched_stems": len(image_stems & label_stems),
        "images_without_json": len(image_stems - label_stems),
        "json_without_image": len(label_stems - image_stems),
    }


def audit_dual_labeled(root: Path) -> dict[str, Any]:
    dataset = root / "a_dual_labels"
    candidates = [dataset, dataset / "dataset"]
    canonical = next(
        (
            candidate
            for candidate in candidates
            if (candidate / "images1").is_dir() and (candidate / "labels").is_dir()
        ),
        dataset,
    )
    return {
        "path": relative(canonical, root),
        "exists": dataset.exists(),
        "pairing": matching_stems(canonical / "images1", canonical / "labels")
        if canonical.exists()
        else {},
        "training_policy": "paired_records_only",
    }


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def audit_akudental(root: Path) -> dict[str, Any]:
    canonical = root / "AKUDENTAL-main" / "AKUDENTAL"
    images_dir = canonical / "images"
    coco_path = canonical / "akudental_instances.json"
    result: dict[str, Any] = {
        "path": relative(canonical, root),
        "exists": canonical.exists(),
        "canonical_images": len(find_files(images_dir, IMAGE_SUFFIXES)) if images_dir.exists() else 0,
        "excluded_top_level_names": ["All_Datasets", "Model_Evaluation_Data_5Fold"],
    }
    if coco_path.exists():
        try:
            coco = load_json(coco_path)
            categories = {str(item["id"]): item["name"] for item in coco.get("categories", [])}
            annotation_counts = Counter(str(item.get("category_id")) for item in coco.get("annotations", []))
            result.update(
                {
                    "coco_status": "ok",
                    "coco_images": len(coco.get("images", [])),
                    "coco_annotations": len(coco.get("annotations", [])),
                    "categories": categories,
                    "annotation_counts": dict(sorted(annotation_counts.items(), key=lambda item: int(item[0]))),
                }
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result["coco_status"] = "error"
            result["error"] = f"{type(exc).__name__}: {exc}"
    else:
        result["coco_status"] = "missing"
    return result


def count_images(path: Path) -> tuple[int, int, int]:
    image_paths = find_files(path, IMAGE_SUFFIXES) if path.exists() else []
    name_counts = Counter(item.name.lower() for item in image_paths)
    return len(image_paths), len(name_counts), sum(count - 1 for count in name_counts.values() if count > 1)


def audit_oralxrays(root: Path) -> dict[str, Any]:
    dataset = root / "CVPR 2025" / "OralXrays-9"
    train = count_images(dataset / "train2017")
    validation = count_images(dataset / "val2017")
    return {
        "path": relative(dataset, root),
        "exists": dataset.exists(),
        "train": {"files": train[0], "unique_names": train[1], "duplicate_files": train[2]},
        "validation": {
            "files": validation[0],
            "unique_names": validation[1],
            "duplicate_files": validation[2],
        },
    }


def audit_dentex(root: Path) -> dict[str, Any]:
    dataset = root / "DENTEX"
    return {
        "path": relative(dataset, root),
        "exists": dataset.exists(),
        "training_archive_present": (dataset / "training_data.zip").exists(),
        "validation_archive_present": (dataset / "validation_data.zip").exists(),
        "extracted_non_archive_files": sum(
            1 for path in dataset.rglob("*") if path.is_file() and path.suffix.lower() != ".zip"
        )
        if dataset.exists()
        else 0,
    }


def audit_hitl(root: Path) -> dict[str, Any]:
    dataset = root / "humansintheloop_teeth-segmentation-on-dental-x-ray-images"
    json_branch = dataset / "Teeth Segmentation JSON" / "d2"
    duplicate_branch = dataset / "Teeth Segmentation PNG" / "d2"
    image_names = {
        path.name for path in (json_branch / "img").glob("*.jpg")
    } if json_branch.exists() else set()
    annotation_names = {
        path.name.removesuffix(".json")
        for path in (json_branch / "ann").glob("*.json")
    } if json_branch.exists() else set()
    duplicate_names = {
        path.name for path in (duplicate_branch / "img").glob("*.jpg")
    } if duplicate_branch.exists() else set()
    return {
        "path": relative(dataset, root),
        "exists": dataset.exists(),
        "json_branch_images": len(image_names),
        "json_branch_annotations": len(annotation_names),
        "paired_images": len(image_names & annotation_names),
        "orphan_images": len(image_names - annotation_names),
        "orphan_annotations": len(annotation_names - image_names),
        "parallel_png_branch_images": len(duplicate_names),
        "parallel_image_names_identical": image_names == duplicate_names and bool(image_names),
        "numbering_system": "Universal_1_32",
        "canonical_conversion": "FDI",
        "ingestion_policy": "JSON_branch_only",
    }

def readiness(report: dict[str, Any]) -> dict[str, Any]:
    dual = report["datasets"]["dual_labeled"]["pairing"]
    aku = report["datasets"]["akudental"]
    oral = report["datasets"]["oralxrays_9"]
    dentex = report["datasets"]["dentex"]
    hitl = report["datasets"]["hitl_teeth_segmentation"]
    return {
        "dual_labeled": "partial_ready"
        if dual.get("matched_stems", 0) > 0 and dual.get("images_without_json", 1) == 0
        else "not_ready",
        "akudental": "structure_ready"
        if aku.get("canonical_images") == aku.get("coco_images") and aku.get("coco_status") == "ok"
        else "not_ready",
        "oralxrays_9": "structure_ready"
        if oral["train"]["files"] > 0 and oral["validation"]["files"] > 0
        else "not_ready",
        "dentex": "archives_ready"
        if dentex.get("training_archive_present") and dentex.get("validation_archive_present")
        else "not_ready",
        "hitl_teeth_segmentation": "structure_ready"
        if hitl.get("paired_images") == 598
        and hitl.get("orphan_images") == 0
        and hitl.get("orphan_annotations") == 0
        and hitl.get("parallel_image_names_identical")
        else "not_ready",
        "training_authorized": False,
        "training_authorization_reason": "Licence, DUA, exhaustiveness, and split registries are not yet fully verified.",
    }


def build_report(root: Path, full_zip_test: bool = False) -> dict[str, Any]:
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    report: dict[str, Any] = {
        "schema_version": "0.1.0",
        "generated_utc": datetime.now(tz=timezone.utc).isoformat(),
        "dataset_root": str(root),
        "partial_downloads": [asdict(item) for item in audit_partial_downloads(root)],
        "archives": [audit_zip(path, root, full_test=full_zip_test) for path in find_files(root, ARCHIVE_SUFFIXES)],
        "datasets": {
            "dual_labeled": audit_dual_labeled(root),
            "akudental": audit_akudental(root),
            "oralxrays_9": audit_oralxrays(root),
            "dentex": audit_dentex(root),
            "hitl_teeth_segmentation": audit_hitl(root),
        },
    }
    report["readiness"] = readiness(report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets"), help="Dataset root to audit")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON")
    parser.add_argument(
        "--full-zip-test",
        action="store_true",
        help="Read every ZIP member and validate CRCs; may be slow for large archives",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(args.root, full_zip_test=args.full_zip_test)
    indent = 2 if args.pretty else None
    payload = json.dumps(report, indent=indent, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + os.linesep, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

