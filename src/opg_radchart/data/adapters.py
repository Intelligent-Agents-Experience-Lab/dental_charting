"""Canonical, non-copying adapters for the first public OPG datasets.

The adapters write JSONL manifests that reference source images in place. Raw
images and source annotations remain immutable.
"""

from __future__ import annotations

import json
import os
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator


SCHEMA_VERSION = "0.1.0"
PERMANENT_FDI = {
    int(f"{quadrant}{position}")
    for quadrant in range(1, 5)
    for position in range(1, 9)
}
DENTEX_FINDING_MAP = {
    "Impacted": "impacted",
    "Caries": "suspected_caries",
    "Periapical Lesion": "suspected_periapical_lesion",
    "Deep Caries": "suspected_deep_caries",
}
ORALXRAYS_LABEL_MAP = {
    "Apical Periodontitis": ("suspected_periapical_lesion", "exact"),
    "Decay": ("suspected_caries", "broader_than_canonical"),
    "Wisdom Tooth": ("source_only_wisdom_tooth", "excluded"),
    "Missing Tooth": ("missing", "exact"),
    "Dental Filling": ("direct_restoration", "exact"),
    "Root Canal Filling": ("root_canal_treatment", "exact"),
    "Implant": ("implant", "exact"),
    "Porcelain Crown": ("crown", "exact"),
    "Ceramic Bridge": ("fixed_bridge", "exact"),
}


class ConversionError(RuntimeError):
    """Raised when source data cannot satisfy the canonical adapter contract."""


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + os.linesep,
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")))
            handle.write("\n")
            count += 1
    os.replace(temporary, path)
    return count


def _source_relative(path: Path, source_root: Path) -> str:
    return path.resolve().relative_to(source_root.resolve()).as_posix()


def _find_dual_canonical(source_root: Path) -> Path:
    for candidate in (source_root, source_root / "dataset"):
        if (candidate / "images1").is_dir() and (candidate / "labels").is_dir():
            return candidate
    raise ConversionError(
        f"Dual-labeled images1/ and labels/ directories were not found under {source_root}"
    )


def _valid_points(points: Any) -> bool:
    return (
        isinstance(points, list)
        and len(points) >= 3
        and all(
            isinstance(point, list)
            and len(point) == 2
            and all(isinstance(value, (int, float)) for value in point)
            for point in points
        )
    )


def convert_dual_labeled(
    source_root: Path,
    output_root: Path,
    version: str = "kaggle-public-500",
) -> dict[str, Any]:
    """Convert only image/JSON pairs from the public Dual-labeled subset."""

    source_root = source_root.resolve()
    canonical = _find_dual_canonical(source_root)
    image_dir = canonical / "images1"
    label_dir = canonical / "labels"
    images = {
        path.stem: path
        for path in sorted(image_dir.iterdir())
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    }
    labels = {path.stem: path for path in sorted(label_dir.glob("*.json"))}
    paired_stems = sorted(images.keys() & labels.keys())
    orphan_images = sorted(images.keys() - labels.keys())
    orphan_labels = sorted(labels.keys() - images.keys())
    output_dir = output_root / "dual_labeled" / version

    image_records: list[dict[str, Any]] = []
    instance_records: list[dict[str, Any]] = []
    invalid_shapes = 0
    invalid_shape_examples: list[dict[str, Any]] = []
    fdi_counts: Counter[str] = Counter()

    for stem in paired_stems:
        annotation_path = labels[stem]
        try:
            annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConversionError(f"Cannot read {annotation_path}: {exc}") from exc
        image_id = f"dual_labeled:{stem}"
        image_records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "dataset_name": "Dual-labeled",
                "dataset_version": version,
                "image_id": image_id,
                "patient_id": None,
                "group_id": image_id,
                "source_subset": "paired-public-500",
                "source_split": None,
                "source_image_path": _source_relative(images[stem], source_root),
                "source_annotation_path": _source_relative(annotation_path, source_root),
                "width": annotation.get("imageWidth"),
                "height": annotation.get("imageHeight"),
                "orientation_verified": False,
                "supervision": {
                    "tooth_instance": "E",
                    "fdi_slot": "E",
                    "treatment_children": "U",
                },
            }
        )
        for shape_index, shape in enumerate(annotation.get("shapes", [])):
            source_label = str(shape.get("label", "")).strip()
            try:
                fdi = int(source_label)
            except ValueError:
                invalid_shapes += 1
                invalid_shape_examples.append(
                    {
                        "annotation": _source_relative(annotation_path, source_root),
                        "shape_index": shape_index,
                        "source_label": source_label,
                        "reason": "non_integer_label",
                    }
                )
                continue
            if fdi not in PERMANENT_FDI and fdi != 91:
                invalid_shapes += 1
                invalid_shape_examples.append(
                    {
                        "annotation": _source_relative(annotation_path, source_root),
                        "shape_index": shape_index,
                        "source_label": source_label,
                        "reason": "unsupported_fdi_label",
                    }
                )
                continue
            points = shape.get("points")
            if not _valid_points(points):
                invalid_shapes += 1
                invalid_shape_examples.append(
                    {
                        "annotation": _source_relative(annotation_path, source_root),
                        "shape_index": shape_index,
                        "source_label": source_label,
                        "reason": "invalid_polygon",
                        "point_count": len(points) if isinstance(points, list) else None,
                    }
                )
                continue
            fdi_counts[str(fdi)] += 1
            instance_records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "dataset_name": "Dual-labeled",
                    "dataset_version": version,
                    "image_id": image_id,
                    "instance_id": f"{image_id}:shape:{shape_index}",
                    "source_label": source_label,
                    "canonical_label": "supernumerary_tooth" if fdi == 91 else "tooth_instance",
                    "fdi": None if fdi == 91 else fdi,
                    "supernumerary_code": 91 if fdi == 91 else None,
                    "supervision_state": "E",
                    "geometry": {"type": "polygon", "points": points},
                    "source_shape_type": shape.get("shape_type"),
                }
            )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "Dual-labeled",
        "dataset_version": version,
        "source_root": str(source_root),
        "output_dir": str(output_dir.resolve()),
        "images_available": len(images),
        "json_labels_available": len(labels),
        "paired_images": len(paired_stems),
        "orphan_images": len(orphan_images),
        "orphan_labels": len(orphan_labels),
        "orphan_label_examples": orphan_labels[:20],
        "instances": len(instance_records),
        "invalid_shapes": invalid_shapes,
        "invalid_shape_examples": invalid_shape_examples[:20],
        "fdi_counts": dict(sorted(fdi_counts.items(), key=lambda item: int(item[0]))),
        "training_policy": "paired_records_only",
    }
    _write_jsonl(output_dir / "images.jsonl", image_records)
    _write_jsonl(output_dir / "instances.jsonl", instance_records)
    _write_json(output_dir / "summary.json", summary)
    return summary


def _akudental_mapping(category_name: str) -> tuple[str, int | None, str]:
    prefix = category_name.split(" - ", 1)[0].strip()
    if prefix.isdigit() and int(prefix) in PERMANENT_FDI:
        return "tooth_instance", int(prefix), "exact"
    if category_name == "Bridge":
        return "fixed_bridge", None, "broader_than_canonical"
    if category_name == "Filling - Crown":
        return "restorative_treatment", None, "broader_than_canonical"
    if category_name == "Implant":
        return "implant", None, "exact"
    return "unmapped", None, "excluded"


def convert_akudental(
    source_root: Path,
    output_root: Path,
    version: str = "v1.0",
) -> dict[str, Any]:
    """Convert only the canonical AKUDENTAL directory, excluding bundled sources."""

    source_root = source_root.resolve()
    canonical = source_root / "AKUDENTAL"
    coco_path = canonical / "akudental_instances.json"
    if not coco_path.is_file():
        raise ConversionError(f"AKUDENTAL COCO file not found: {coco_path}")
    try:
        coco = json.loads(coco_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConversionError(f"Cannot read {coco_path}: {exc}") from exc

    categories = {int(item["id"]): str(item["name"]) for item in coco.get("categories", [])}
    images_by_id = {int(item["id"]): item for item in coco.get("images", [])}
    output_dir = output_root / "akudental" / version
    image_records: list[dict[str, Any]] = []
    missing_images: list[str] = []

    for image_id_number, image in sorted(images_by_id.items()):
        file_name = str(image["file_name"])
        source_image = canonical / "images" / file_name
        if not source_image.is_file():
            missing_images.append(file_name)
        canonical_image_id = f"akudental:{image_id_number}"
        image_records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "dataset_name": "AKUDENTAL",
                "dataset_version": version,
                "image_id": canonical_image_id,
                "patient_id": None,
                "group_id": canonical_image_id,
                "source_subset": "canonical",
                "source_split": None,
                "source_image_id": image_id_number,
                "source_image_path": _source_relative(source_image, source_root),
                "source_annotation_path": _source_relative(coco_path, source_root),
                "width": image.get("width"),
                "height": image.get("height"),
                "orientation_verified": False,
                "supervision": {
                    "tooth_instance": "E",
                    "fdi_slot": "E",
                    "implant": "E",
                    "fixed_bridge": "E",
                    "restorative_treatment": "E",
                    "direct_restoration": "N",
                    "crown": "N",
                },
            }
        )

    instance_records: list[dict[str, Any]] = []
    canonical_counts: Counter[str] = Counter()
    unmapped_categories: set[str] = set()
    for annotation in sorted(coco.get("annotations", []), key=lambda item: int(item["id"])):
        category_name = categories.get(int(annotation["category_id"]), "")
        canonical_label, fdi, mapping_type = _akudental_mapping(category_name)
        canonical_counts[canonical_label] += 1
        if canonical_label == "unmapped":
            unmapped_categories.add(category_name)
        image_id = f"akudental:{int(annotation['image_id'])}"
        instance_records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "dataset_name": "AKUDENTAL",
                "dataset_version": version,
                "image_id": image_id,
                "instance_id": f"{image_id}:annotation:{int(annotation['id'])}",
                "source_label": category_name,
                "source_category_id": int(annotation["category_id"]),
                "canonical_label": canonical_label,
                "fdi": fdi,
                "mapping_type": mapping_type,
                "supervision_state": "E" if canonical_label != "unmapped" else "N",
                "bbox_xywh": annotation.get("bbox"),
                "segmentation": annotation.get("segmentation"),
                "area": annotation.get("area"),
                "iscrowd": annotation.get("iscrowd", 0),
            }
        )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "AKUDENTAL",
        "dataset_version": version,
        "source_root": str(source_root),
        "output_dir": str(output_dir.resolve()),
        "images": len(image_records),
        "instances": len(instance_records),
        "missing_images": missing_images,
        "categories": categories,
        "canonical_counts": dict(sorted(canonical_counts.items())),
        "unmapped_categories": sorted(unmapped_categories),
        "excluded_source_directories": ["All_Datasets", "Model_Evaluation_Data_5Fold"],
    }
    _write_jsonl(output_dir / "images.jsonl", image_records)
    _write_jsonl(output_dir / "instances.jsonl", instance_records)
    _write_json(output_dir / "summary.json", summary)
    return summary


def convert_oralxrays9(
    source_root: Path,
    output_root: Path,
    version: str = "CVPR-2025",
) -> dict[str, Any]:
    """Convert the extracted OralXrays-9 COCO train and validation splits."""

    source_root = source_root.resolve()
    output_dir = output_root / "oralxrays9" / version
    image_records: list[dict[str, Any]] = []
    instance_records: list[dict[str, Any]] = []
    category_contract: dict[int, str] | None = None
    missing_images: list[str] = []
    split_counts: dict[str, dict[str, int]] = {}
    canonical_counts: Counter[str] = Counter()
    undefined_category_annotations = 0
    undefined_category_examples: list[dict[str, Any]] = []

    for split in ("train2017", "val2017"):
        annotation_path = source_root / "annotations" / f"instances_{split}.json"
        image_dir = source_root / split
        if not annotation_path.is_file():
            raise ConversionError(f"OralXrays-9 annotation file not found: {annotation_path}")
        if not image_dir.is_dir():
            raise ConversionError(f"OralXrays-9 image directory not found: {image_dir}")
        try:
            payload = json.loads(annotation_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConversionError(f"Cannot read {annotation_path}: {exc}") from exc

        categories = {
            int(item["id"]): str(item["name"])
            for item in payload.get("categories", [])
        }
        if category_contract is None:
            category_contract = categories
        elif categories != category_contract:
            raise ConversionError(
                "OralXrays-9 category definitions differ between train and validation"
            )
        unknown = sorted(set(categories.values()) - set(ORALXRAYS_LABEL_MAP))
        if unknown:
            raise ConversionError(f"Unmapped OralXrays-9 source categories: {unknown}")

        images_by_id = {
            int(item["id"]): item for item in payload.get("images", [])
        }
        for source_image_id, source_image in sorted(images_by_id.items()):
            file_name = str(source_image["file_name"])
            source_image_path = image_dir / file_name
            if not source_image_path.is_file():
                missing_images.append(f"{split}/{file_name}")
            image_id = f"oralxrays9:{split}:{source_image_id}"
            image_records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "dataset_name": "OralXrays-9",
                    "dataset_version": version,
                    "image_id": image_id,
                    "patient_id": None,
                    "group_id": image_id,
                    "source_subset": split,
                    "source_split": "train" if split == "train2017" else "validation",
                    "source_image_id": source_image_id,
                    "source_image_path": _source_relative(source_image_path, source_root),
                    "source_annotation_path": _source_relative(annotation_path, source_root),
                    "width": source_image.get("width"),
                    "height": source_image.get("height"),
                    "orientation_verified": False,
                    "supervision": {
                        canonical_label: "P"
                        for canonical_label, mapping_type in ORALXRAYS_LABEL_MAP.values()
                        if mapping_type != "excluded"
                    },
                }
            )

        for annotation in sorted(
            payload.get("annotations", []), key=lambda item: int(item["id"])
        ):
            source_image_id = int(annotation["image_id"])
            if source_image_id not in images_by_id:
                raise ConversionError(
                    f"OralXrays-9 annotation references unknown image {source_image_id}"
                )
            source_category_id = int(annotation["category_id"])
            if source_category_id not in categories:
                undefined_category_annotations += 1
                if len(undefined_category_examples) < 20:
                    undefined_category_examples.append(
                        {
                            "split": split,
                            "annotation_id": int(annotation["id"]),
                            "image_id": source_image_id,
                            "source_category_id": source_category_id,
                        }
                    )
                continue
            source_label = categories[source_category_id]
            canonical_label, mapping_type = ORALXRAYS_LABEL_MAP[source_label]
            canonical_counts[canonical_label] += 1
            image_id = f"oralxrays9:{split}:{source_image_id}"
            instance_records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "dataset_name": "OralXrays-9",
                    "dataset_version": version,
                    "image_id": image_id,
                    "instance_id": f"{image_id}:annotation:{int(annotation['id'])}",
                    "source_label": source_label,
                    "source_category_id": source_category_id,
                    "canonical_label": canonical_label,
                    "fdi": None,
                    "mapping_type": mapping_type,
                    "supervision_state": "N" if mapping_type == "excluded" else "P",
                    "bbox_xywh": annotation.get("bbox"),
                    "segmentation": annotation.get("segmentation"),
                    "area": annotation.get("area"),
                    "iscrowd": annotation.get("iscrowd", 0),
                    "ignore": annotation.get("ignore", 0),
                }
            )
        split_counts[split] = {
            "images": len(images_by_id),
            "instances": len(payload.get("annotations", [])),
        }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "OralXrays-9",
        "dataset_version": version,
        "source_root": str(source_root),
        "output_dir": str(output_dir.resolve()),
        "images": len(image_records),
        "instances": len(instance_records),
        "missing_images": missing_images,
        "categories": category_contract or {},
        "canonical_counts": dict(sorted(canonical_counts.items())),
        "splits": split_counts,
        "negative_label_policy": "unlabelled_not_negative",
        "excluded_from_canonical_training": ["Wisdom Tooth"],
        "undefined_category_annotations": undefined_category_annotations,
        "undefined_category_examples": undefined_category_examples,
    }
    _write_jsonl(output_dir / "images.jsonl", image_records)
    _write_jsonl(output_dir / "instances.jsonl", instance_records)
    _write_json(output_dir / "summary.json", summary)
    return summary


def _category_lookup(payload: dict[str, Any], key: str) -> dict[int, str]:
    return {int(item["id"]): str(item["name"]) for item in payload.get(key, [])}


def _dentex_instance(
    annotation: dict[str, Any],
    payload: dict[str, Any],
    image_id: str,
    dataset_version: str,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "DENTEX",
        "dataset_version": dataset_version,
        "image_id": image_id,
        "instance_id": f"{image_id}:annotation:{int(annotation['id'])}",
        "bbox_xywh": annotation.get("bbox"),
        "segmentation": annotation.get("segmentation"),
        "area": annotation.get("area"),
        "iscrowd": annotation.get("iscrowd", 0),
    }
    if "category_id" in annotation:
        categories = _category_lookup(payload, "categories")
        quadrant = int(categories[int(annotation["category_id"])])
        record.update(
            {
                "source_labels": {"quadrant": quadrant},
                "canonical_label": "quadrant_region",
                "quadrant": quadrant,
                "fdi": None,
                "supervision_state": "E",
            }
        )
        return record

    quadrant_categories = _category_lookup(payload, "categories_1")
    position_categories = _category_lookup(payload, "categories_2")
    quadrant = int(quadrant_categories[int(annotation["category_id_1"])])
    position = int(position_categories[int(annotation["category_id_2"])])
    fdi = int(f"{quadrant}{position}")
    source_labels: dict[str, Any] = {"quadrant": quadrant, "position": position}
    finding = None
    if "category_id_3" in annotation:
        disease_categories = _category_lookup(payload, "categories_3")
        disease = disease_categories[int(annotation["category_id_3"])]
        source_labels["disease"] = disease
        finding = DENTEX_FINDING_MAP.get(disease)
    record.update(
        {
            "source_labels": source_labels,
            "canonical_label": "tooth_instance",
            "quadrant": quadrant,
            "fdi": fdi,
            "supervision_state": "E",
            "finding_label": finding,
            "finding_supervision_state": "P" if finding else None,
        }
    )
    return record


def _zip_uri(archive_path: Path, member: str) -> str:
    return f"zip://{archive_path.resolve().as_posix()}!/{member}"


def _dentex_training_records(
    archive_path: Path,
    dataset_version: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int]:
    images: list[dict[str, Any]] = []
    instances: list[dict[str, Any]] = []
    subset_summaries: list[dict[str, Any]] = []
    missing_members = 0
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        json_members = sorted(name for name in names if name.lower().endswith(".json"))
        for json_member in json_members:
            payload = json.loads(archive.read(json_member))
            json_path = PurePosixPath(json_member)
            subset = json_path.parent.name
            image_prefix = json_path.parent / "xrays"
            source_images_by_id = {
                int(item["id"]): item for item in payload.get("images", [])
            }
            subset_missing = 0
            for source_image in sorted(payload.get("images", []), key=lambda item: int(item["id"])):
                member = str(image_prefix / str(source_image["file_name"]))
                if member not in names:
                    subset_missing += 1
                    missing_members += 1
                stem = Path(str(source_image["file_name"])).stem
                image_id = f"dentex:train:{subset}:{stem}"
                supervision = {"quadrant": "E"}
                if "enumeration" in subset:
                    # The diagnosis task numbers abnormal teeth only. Silence
                    # cannot supervise missing teeth in a complete chart.
                    supervision["fdi_slot"] = "P" if ("disease" in subset or "diagnosis" in subset) else "E"
                if "disease" in subset:
                    supervision["diagnosis_positive"] = "P"
                    supervision["diagnosis_negative"] = "U"
                images.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "dataset_name": "DENTEX",
                        "dataset_version": dataset_version,
                        "image_id": image_id,
                        "patient_id": None,
                        "group_id": image_id,
                        "source_subset": subset,
                        "source_split": "train",
                        "source_image_id": int(source_image["id"]),
                        "source_image_path": _zip_uri(archive_path, member),
                        "source_annotation_path": _zip_uri(archive_path, json_member),
                        "width": source_image.get("width"),
                        "height": source_image.get("height"),
                        "orientation_verified": False,
                        "supervision": supervision,
                    }
                )
            for annotation in sorted(
                payload.get("annotations", []), key=lambda item: int(item["id"])
            ):
                source_image_id = int(annotation["image_id"])
                source_image = source_images_by_id[source_image_id]
                stem = Path(str(source_image["file_name"])).stem
                image_id = f"dentex:train:{subset}:{stem}"
                instances.append(
                    _dentex_instance(annotation, payload, image_id, dataset_version)
                )
            subset_summaries.append(
                {
                    "subset": subset,
                    "annotation_member": json_member,
                    "images": len(payload.get("images", [])),
                    "annotations": len(payload.get("annotations", [])),
                    "missing_image_members": subset_missing,
                    "category_keys": sorted(key for key in payload if key.startswith("categories")),
                }
            )
    return images, instances, subset_summaries, missing_members


def _dentex_validation_records(
    archive_path: Path,
    dataset_version: str,
) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    excluded_checkpoints = 0
    with zipfile.ZipFile(archive_path) as archive:
        for member in sorted(archive.namelist()):
            if not member.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            if ".ipynb_checkpoints" in member:
                excluded_checkpoints += 1
                continue
            member_path = PurePosixPath(member)
            parts = member_path.parts
            subset = parts[1] if len(parts) > 2 else "validation"
            stem = Path(member_path.name).stem
            image_id = f"dentex:validation:{subset}:{stem}"
            records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "dataset_name": "DENTEX",
                    "dataset_version": dataset_version,
                    "image_id": image_id,
                    "patient_id": None,
                    "group_id": image_id,
                    "source_subset": subset,
                    "source_split": "validation",
                    "source_image_id": None,
                    "source_image_path": _zip_uri(archive_path, member),
                    "source_annotation_path": None,
                    "width": None,
                    "height": None,
                    "orientation_verified": False,
                    "supervision": {},
                }
            )
    return records, excluded_checkpoints


def convert_dentex(
    source_root: Path,
    output_root: Path,
    version: str = "MICCAI-2023",
) -> dict[str, Any]:
    """Create canonical DENTEX records directly from the source ZIP files."""

    source_root = source_root.resolve()
    training_zip = source_root / "training_data.zip"
    validation_zip = source_root / "validation_data.zip"
    for archive_path in (training_zip, validation_zip):
        if not archive_path.is_file():
            raise ConversionError(f"DENTEX archive not found: {archive_path}")
        if archive_path.with_suffix(archive_path.suffix + ".crdownload").exists():
            raise ConversionError(f"DENTEX archive is still downloading: {archive_path}")

    train_images, instances, subset_summaries, missing_members = _dentex_training_records(
        training_zip, version
    )
    validation_images, excluded_checkpoints = _dentex_validation_records(
        validation_zip, version
    )
    image_records = train_images + validation_images
    output_dir = output_root / "dentex" / version
    image_ids = [record["image_id"] for record in image_records]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "DENTEX",
        "dataset_version": version,
        "source_root": str(source_root),
        "output_dir": str(output_dir.resolve()),
        "images": len(image_records),
        "training_images": len(train_images),
        "validation_images": len(validation_images),
        "instances": len(instances),
        "duplicate_image_ids": len(image_ids) - len(set(image_ids)),
        "missing_archive_image_members": missing_members,
        "excluded_validation_checkpoints": excluded_checkpoints,
        "subsets": subset_summaries,
        "image_storage": "zip_uri",
        "extraction_required_for_training": True,
    }
    _write_jsonl(output_dir / "images.jsonl", image_records)
    _write_jsonl(output_dir / "instances.jsonl", instances)
    _write_json(output_dir / "summary.json", summary)
    return summary

