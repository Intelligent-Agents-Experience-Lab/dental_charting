"""Validation for generated canonical JSONL manifests."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from .adapters import PERMANENT_FDI


def read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                yield line_number, json.loads(line)


def validate_manifest_directory(path: Path) -> dict[str, Any]:
    images_path = path / "images.jsonl"
    instances_path = path / "instances.jsonl"
    summary_path = path / "summary.json"
    errors: list[str] = []
    warnings: list[str] = []
    for required in (images_path, instances_path, summary_path):
        if not required.is_file():
            errors.append(f"Missing required file: {required.name}")
    if errors:
        return {"path": str(path.resolve()), "valid": False, "errors": errors, "warnings": warnings}

    image_ids: list[str] = []
    image_rows = 0
    missing_patient_ids = 0
    try:
        for line_number, record in read_jsonl(images_path):
            image_rows += 1
            for key in ("schema_version", "dataset_name", "dataset_version", "image_id", "source_image_path"):
                if key not in record or record[key] in (None, ""):
                    errors.append(f"images.jsonl:{line_number}: missing {key}")
            image_ids.append(str(record.get("image_id")))
            if record.get("patient_id") is None:
                missing_patient_ids += 1
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        errors.append(f"Cannot parse images.jsonl: {type(exc).__name__}: {exc}")

    duplicate_images = [item for item, count in Counter(image_ids).items() if count > 1]
    if duplicate_images:
        errors.append(f"Duplicate image_id values: {duplicate_images[:10]}")
    image_id_set = set(image_ids)

    instance_ids: list[str] = []
    instance_rows = 0
    unknown_image_references = 0
    invalid_fdi = 0
    invalid_polygons = 0
    try:
        for line_number, record in read_jsonl(instances_path):
            instance_rows += 1
            for key in ("schema_version", "dataset_name", "dataset_version", "image_id", "instance_id", "canonical_label"):
                if key not in record or record[key] in (None, ""):
                    errors.append(f"instances.jsonl:{line_number}: missing {key}")
            instance_ids.append(str(record.get("instance_id")))
            if record.get("image_id") not in image_id_set:
                unknown_image_references += 1
            fdi = record.get("fdi")
            if fdi is not None and fdi not in PERMANENT_FDI:
                invalid_fdi += 1
            geometry = record.get("geometry")
            if geometry and geometry.get("type") == "polygon":
                points = geometry.get("points")
                if not isinstance(points, list) or len(points) < 3:
                    invalid_polygons += 1
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        errors.append(f"Cannot parse instances.jsonl: {type(exc).__name__}: {exc}")

    duplicate_instances = [item for item, count in Counter(instance_ids).items() if count > 1]
    if duplicate_instances:
        errors.append(f"Duplicate instance_id values: {duplicate_instances[:10]}")
    if unknown_image_references:
        errors.append(f"Instances referencing unknown images: {unknown_image_references}")
    if invalid_fdi:
        errors.append(f"Instances with invalid permanent FDI values: {invalid_fdi}")
    if invalid_polygons:
        errors.append(f"Instances with invalid polygons: {invalid_polygons}")

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected_images = summary.get("images", summary.get("paired_images"))
        if expected_images is not None and int(expected_images) != image_rows:
            errors.append(f"summary image count {expected_images} does not match images.jsonl {image_rows}")
        expected_instances = summary.get("instances")
        if expected_instances is not None and int(expected_instances) != instance_rows:
            errors.append(f"summary instance count {expected_instances} does not match instances.jsonl {instance_rows}")
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        errors.append(f"Cannot parse summary.json: {type(exc).__name__}: {exc}")

    if missing_patient_ids:
        warnings.append(
            f"Images without patient identifiers: {missing_patient_ids}; duplicate grouping is required before splitting"
        )
    return {
        "path": str(path.resolve()),
        "valid": not errors,
        "images": image_rows,
        "instances": instance_rows,
        "missing_patient_ids": missing_patient_ids,
        "errors": errors,
        "warnings": warnings,
    }


def validate_manifest_tree(root: Path) -> dict[str, Any]:
    manifest_dirs = sorted({path.parent for path in root.rglob("images.jsonl")})
    datasets = [validate_manifest_directory(path) for path in manifest_dirs]
    return {
        "root": str(root.resolve()),
        "datasets": datasets,
        "valid": bool(datasets) and all(dataset["valid"] for dataset in datasets),
        "dataset_count": len(datasets),
        "error_count": sum(len(dataset["errors"]) for dataset in datasets),
        "warning_count": sum(len(dataset["warnings"]) for dataset in datasets),
    }

