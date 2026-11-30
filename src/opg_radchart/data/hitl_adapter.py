"""Adapter for the Human-in-the-Loop panoramic tooth segmentation dataset."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .adapters import ConversionError, SCHEMA_VERSION


UNIVERSAL_TO_FDI = {
    1: 18, 2: 17, 3: 16, 4: 15, 5: 14, 6: 13, 7: 12, 8: 11,
    9: 21, 10: 22, 11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28,
    17: 38, 18: 37, 19: 36, 20: 35, 21: 34, 22: 33, 23: 32, 24: 31,
    25: 41, 26: 42, 27: 43, 28: 44, 29: 45, 30: 46, 31: 47, 32: 48,
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + os.linesep,
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")))
            handle.write("\n")
    os.replace(temporary, path)


def convert_hitl_teeth_segmentation(
    source_root: Path,
    output_root: Path,
    version: str = "kaggle-local-598",
) -> dict[str, Any]:
    """Convert the JSON branch once; the PNG branch duplicates its images."""

    source_root = source_root.resolve()
    branch = source_root / "Teeth Segmentation JSON" / "d2"
    image_dir = branch / "img"
    annotation_dir = branch / "ann"
    if not image_dir.is_dir() or not annotation_dir.is_dir():
        raise ConversionError(f"HITL JSON branch not found under {source_root}")
    images = {path.name: path for path in sorted(image_dir.glob("*.jpg"))}
    annotations = {
        path.name.removesuffix(".json"): path
        for path in sorted(annotation_dir.glob("*.json"))
    }
    paired = sorted(images.keys() & annotations.keys())
    output_dir = output_root / "hitl_teeth_segmentation" / version
    image_records: list[dict[str, Any]] = []
    instance_records: list[dict[str, Any]] = []
    invalid_objects: list[dict[str, Any]] = []
    fdi_counts: Counter[str] = Counter()

    for file_name in paired:
        annotation_path = annotations[file_name]
        try:
            payload = json.loads(annotation_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConversionError(f"Cannot read {annotation_path}: {exc}") from exc
        stem = Path(file_name).stem
        image_id = f"hitl_teeth_segmentation:{stem}"
        size = payload.get("size", {})
        image_records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "dataset_name": "HITL Teeth Segmentation",
                "dataset_version": version,
                "image_id": image_id,
                "patient_id": None,
                "group_id": image_id,
                "source_subset": "json-branch-d2",
                "source_split": None,
                "source_image_path": images[file_name].relative_to(source_root).as_posix(),
                "source_annotation_path": annotation_path.relative_to(source_root).as_posix(),
                "width": size.get("width"),
                "height": size.get("height"),
                "orientation_verified": False,
                "supervision": {
                    "tooth_instance": "E",
                    "fdi_slot": "E",
                    "missing": "N",
                },
            }
        )
        for object_index, obj in enumerate(payload.get("objects", [])):
            source_label = str(obj.get("classTitle", "")).strip()
            try:
                universal_number = int(source_label)
            except ValueError:
                universal_number = 0
            points = obj.get("points", {}).get("exterior")
            if (
                universal_number not in UNIVERSAL_TO_FDI
                or obj.get("geometryType") != "polygon"
                or not isinstance(points, list)
                or len(points) < 3
            ):
                invalid_objects.append(
                    {
                        "annotation": annotation_path.relative_to(source_root).as_posix(),
                        "object_index": object_index,
                        "source_label": source_label,
                        "geometry_type": obj.get("geometryType"),
                    }
                )
                continue
            fdi = UNIVERSAL_TO_FDI[universal_number]
            fdi_counts[str(fdi)] += 1
            instance_records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "dataset_name": "HITL Teeth Segmentation",
                    "dataset_version": version,
                    "image_id": image_id,
                    "instance_id": f"{image_id}:object:{object_index}",
                    "source_label": source_label,
                    "source_numbering_system": "Universal",
                    "source_object_id": obj.get("id"),
                    "canonical_label": "tooth_instance",
                    "fdi": fdi,
                    "mapping_type": "exact_numbering_conversion",
                    "supervision_state": "E",
                    "geometry": {"type": "polygon", "points": points},
                    "interior_polygons": obj.get("points", {}).get("interior", []),
                }
            )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "HITL Teeth Segmentation",
        "dataset_version": version,
        "source_root": str(source_root),
        "output_dir": str(output_dir.resolve()),
        "images": len(image_records),
        "instances": len(instance_records),
        "paired_images": len(paired),
        "orphan_images": len(images.keys() - annotations.keys()),
        "orphan_annotations": len(annotations.keys() - images.keys()),
        "invalid_objects": len(invalid_objects),
        "invalid_object_examples": invalid_objects[:20],
        "fdi_counts": dict(sorted(fdi_counts.items(), key=lambda item: int(item[0]))),
        "source_numbering_system": "Universal_1_32",
        "canonical_numbering_system": "FDI",
        "excluded_duplicate_representation": "Teeth Segmentation PNG",
        "training_role": "tooth_instance_segmentation_and_fdi_pretraining",
    }
    _write_jsonl(output_dir / "images.jsonl", image_records)
    _write_jsonl(output_dir / "instances.jsonl", instance_records)
    _write_json(output_dir / "summary.json", summary)
    return summary
