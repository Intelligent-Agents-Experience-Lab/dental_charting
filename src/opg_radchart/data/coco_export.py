"""Training-oriented unified COCO export from canonical JSONL manifests."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image


CATEGORY_DEFINITIONS = [
    (1, "tooth_instance", "structure"),
    (2, "supernumerary_tooth", "structure"),
    (3, "implant", "occupancy"),
    (4, "missing", "occupancy"),
    (5, "pontic", "occupancy"),
    (6, "residual_root", "occupancy"),
    (7, "impacted", "occupancy"),
    (8, "restorative_treatment", "treatment"),
    (9, "direct_restoration", "treatment"),
    (10, "crown", "treatment"),
    (11, "root_canal_treatment", "treatment"),
    (12, "apical_surgery", "treatment"),
    (13, "orthodontic_device", "treatment"),
    (14, "surgical_device", "treatment"),
    (15, "fixed_bridge", "prosthesis_group"),
    (16, "suspected_caries", "finding"),
    (17, "suspected_deep_caries", "finding"),
    (18, "suspected_periapical_lesion", "finding"),
    (19, "periodontal_bone_loss_flag", "finding"),
    (20, "root_resorption", "finding"),
    (21, "furcation_lesion", "finding"),
    (22, "quadrant_region", "region"),
]
CATEGORY_ID = {name: category_id for category_id, name, _ in CATEGORY_DEFINITIONS}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_exact_groups(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    groups: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("recommended_group_id"):
                groups[row["image_id"]] = row["recommended_group_id"]
    return groups


def _load_perceptual_groups(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    summary = json.loads(path.read_text(encoding="utf-8"))
    groups: dict[str, str] = {}
    for group in summary.get("strong_groups", []):
        for image_id in group["image_ids"]:
            groups[image_id] = group["group_id"]
    return groups


def _safe_image_name(image_id: str, source_path: str) -> str:
    suffix = Path(source_path.split("!/", 1)[-1]).suffix.lower() or ".bin"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", image_id).strip("_.")
    digest = hashlib.sha1(image_id.encode("utf-8")).hexdigest()[:10]
    return f"{stem[:120]}_{digest}{suffix}"


def _parse_zip_uri(uri: str) -> tuple[Path, str]:
    archive, separator, member = uri.removeprefix("zip://").partition("!/")
    if not separator:
        raise ValueError(f"Invalid zip URI: {uri}")
    return Path(archive), member


def _materialize(
    source_root: Path,
    source_path: str,
    target: Path,
    archives: dict[Path, zipfile.ZipFile],
) -> str:
    if target.is_file():
        return "existing"
    target.parent.mkdir(parents=True, exist_ok=True)
    if source_path.startswith("zip://"):
        archive_path, member = _parse_zip_uri(source_path)
        if archive_path not in archives:
            archives[archive_path] = zipfile.ZipFile(archive_path)
        archive = archives[archive_path]
        temporary = target.with_suffix(target.suffix + ".tmp")
        with archive.open(member) as source, temporary.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=4 * 1024 * 1024)
        os.replace(temporary, target)
        return "extracted"
    source = source_root / Path(source_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    try:
        os.link(source, target)
        return "hardlinked"
    except OSError:
        shutil.copy2(source, target)
        return "copied"


def _polygon_geometry(record: dict[str, Any]) -> tuple[list[list[float]], list[float]] | None:
    geometry = record.get("geometry")
    if not geometry or geometry.get("type") != "polygon":
        return None
    points = geometry.get("points") or []
    if len(points) < 3:
        return None
    flat = [float(value) for point in points for value in point]
    xs = flat[0::2]
    ys = flat[1::2]
    return [flat], [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def _normalise_segmentation(value: Any) -> Any:
    if not value:
        return []
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return value
    return []


def _annotation_area(segmentation: Any, bbox: list[float]) -> float:
    if isinstance(segmentation, list) and segmentation:
        area = 0.0
        for polygon in segmentation:
            if not isinstance(polygon, list) or len(polygon) < 6:
                continue
            xs = polygon[0::2]
            ys = polygon[1::2]
            area += abs(
                sum(
                    xs[index] * ys[(index + 1) % len(xs)]
                    - ys[index] * xs[(index + 1) % len(xs)]
                    for index in range(len(xs))
                )
            ) / 2
        if area > 0:
            return area
    return max(0.0, float(bbox[2])) * max(0.0, float(bbox[3]))


def export_unified_coco(
    canonical_root: Path,
    output_dir: Path,
    *,
    exact_registry: Path | None = None,
    perceptual_summary: Path | None = None,
    materialize_images: bool = True,
) -> dict[str, Any]:
    """Export all canonical records to one COCO file and one image namespace."""

    exact_groups = _load_exact_groups(exact_registry)
    perceptual_groups = _load_perceptual_groups(perceptual_summary)
    manifest_rows: list[tuple[dict[str, Any], Path]] = []
    instances_by_image: dict[str, list[dict[str, Any]]] = {}
    source_manifests = []
    for images_path in sorted(canonical_root.rglob("images.jsonl")):
        manifest_dir = images_path.parent
        summary = json.loads((manifest_dir / "summary.json").read_text(encoding="utf-8"))
        source_root = Path(summary["source_root"])
        images = _read_jsonl(images_path)
        instances = _read_jsonl(manifest_dir / "instances.jsonl")
        for instance in instances:
            instances_by_image.setdefault(instance["image_id"], []).append(instance)
        manifest_rows.extend((image, source_root) for image in images)
        source_manifests.append(
            {
                "dataset_name": summary["dataset_name"],
                "dataset_version": summary["dataset_version"],
                "images": len(images),
                "instances": len(instances),
            }
        )

    manifest_rows.sort(key=lambda item: item[0]["image_id"])
    image_numeric_ids = {
        image["image_id"]: index
        for index, (image, _) in enumerate(manifest_rows, start=1)
    }
    coco_images: list[dict[str, Any]] = []
    materialization_counts: dict[str, int] = {}
    archives: dict[Path, zipfile.ZipFile] = {}
    try:
        for image, source_root in manifest_rows:
            image_id = image["image_id"]
            source_path = str(image["source_image_path"])
            file_name = _safe_image_name(image_id, source_path)
            target = output_dir / "images" / file_name
            if materialize_images:
                method = _materialize(source_root, source_path, target, archives)
                materialization_counts[method] = materialization_counts.get(method, 0) + 1
            width = image.get("width")
            height = image.get("height")
            if materialize_images and (width is None or height is None):
                with Image.open(target) as opened:
                    width, height = opened.size
            leakage_group = perceptual_groups.get(
                image_id, exact_groups.get(image_id, f"image:{image_id}")
            )
            coco_images.append(
                {
                    "id": image_numeric_ids[image_id],
                    "file_name": f"images/{file_name}",
                    "width": width,
                    "height": height,
                    "dataset_name": image["dataset_name"],
                    "dataset_version": image["dataset_version"],
                    "canonical_image_id": image_id,
                    "patient_id": image.get("patient_id"),
                    "source_split": image.get("source_split"),
                    "source_subset": image.get("source_subset"),
                    "source_image_path": source_path,
                    "supervision": image.get("supervision", {}),
                    "leakage_group_id": leakage_group,
                }
            )
    finally:
        for archive in archives.values():
            archive.close()

    coco_annotations: list[dict[str, Any]] = []
    excluded_instances = 0
    annotation_id = 1
    for image, _ in manifest_rows:
        for instance in instances_by_image.get(image["image_id"], []):
            labels = [
                (
                    instance.get("canonical_label"),
                    instance.get("supervision_state"),
                    "primary",
                )
            ]
            if instance.get("finding_label"):
                labels.append(
                    (
                        instance["finding_label"],
                        instance.get("finding_supervision_state"),
                        "finding",
                    )
                )
            polygon = _polygon_geometry(instance)
            if polygon:
                polygon_segmentation, polygon_bbox = polygon
            else:
                polygon_segmentation, polygon_bbox = [], None
            bbox_value = instance.get("bbox_xywh") or polygon_bbox
            if bbox_value is None:
                excluded_instances += len(labels)
                continue
            bbox = [float(value) for value in bbox_value]
            segmentation = polygon_segmentation or _normalise_segmentation(
                instance.get("segmentation")
            )
            for label, supervision_state, role in labels:
                if label not in CATEGORY_ID or supervision_state == "N":
                    excluded_instances += 1
                    continue
                coco_annotations.append(
                    {
                        "id": annotation_id,
                        "image_id": image_numeric_ids[image["image_id"]],
                        "category_id": CATEGORY_ID[label],
                        "bbox": bbox,
                        "segmentation": segmentation,
                        "area": float(instance.get("area") or _annotation_area(segmentation, bbox)),
                        "iscrowd": int(instance.get("iscrowd", 0)),
                        "canonical_label": label,
                        "canonical_instance_id": instance["instance_id"],
                        "source_label": instance.get("source_label", instance.get("source_labels")),
                        "supervision_state": supervision_state,
                        "mapping_type": instance.get("mapping_type"),
                        "annotation_role": role,
                        "fdi": instance.get("fdi"),
                    }
                )
                annotation_id += 1

    payload = {
        "info": {
            "description": "OPG-RadChart unified canonical COCO dataset",
            "version": "0.1.0",
            "supervision_states": {
                "E": "exhaustive",
                "P": "positive_only",
                "N": "not_labelled",
                "U": "unclear",
                "W": "weak_derived",
            },
            "split_policy": "leakage_group_id must not cross splits",
            "source_manifests": source_manifests,
        },
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [
            {"id": category_id, "name": name, "supercategory": supercategory}
            for category_id, name, supercategory in CATEGORY_DEFINITIONS
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    annotations_path = output_dir / "annotations.json"
    temporary = annotations_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(temporary, annotations_path)
    summary = {
        "output_dir": str(output_dir.resolve()),
        "annotations_path": str(annotations_path.resolve()),
        "images": len(coco_images),
        "annotations": len(coco_annotations),
        "categories": len(CATEGORY_DEFINITIONS),
        "excluded_annotation_labels": excluded_instances,
        "materialize_images": materialize_images,
        "materialization_counts": materialization_counts,
        "source_manifests": source_manifests,
        "split_status": "pending full duplicate review and group-aware assignment",
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + os.linesep,
        encoding="utf-8",
    )
    return summary
