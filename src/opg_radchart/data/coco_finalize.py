"""Duplicate-aware validation and split finalization for unified COCO."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from .perceptual import HASH_HEIGHT, HASH_WIDTH, _UnionFind, _bands


def _fingerprint(record: dict[str, Any], root: Path) -> dict[str, Any]:
    result = {
        "image_id": int(record["id"]),
        "canonical_image_id": record["canonical_image_id"],
        "dataset_name": record["dataset_name"],
        "file_name": record["file_name"],
        "status": "ok",
    }
    try:
        data = (root / record["file_name"]).read_bytes()
        result["sha256"] = hashlib.sha256(data).hexdigest()
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image)
            width, height = image.size
            gray = image.convert("L").resize(
                (HASH_WIDTH + 1, HASH_HEIGHT), Image.Resampling.LANCZOS
            )
            pixels = list(gray.getdata())
        value = 0
        row_width = HASH_WIDTH + 1
        for y in range(HASH_HEIGHT):
            offset = y * row_width
            for x in range(HASH_WIDTH):
                value = (value << 1) | (
                    pixels[offset + x] > pixels[offset + x + 1]
                )
        result.update(
            {
                "dhash128": f"{value:032x}",
                "hash_value": value,
                "width": width,
                "height": height,
            }
        )
    except (OSError, ValueError) as exc:
        result.update(
            {
                "status": f"error:{type(exc).__name__}",
                "sha256": None,
                "dhash128": None,
                "hash_value": None,
                "width": None,
                "height": None,
            }
        )
    return result


def finalize_unified_coco(
    coco_root: Path,
    output_dir: Path,
    *,
    strong_distance: int = 4,
    candidate_distance: int = 8,
    workers: int = 4,
) -> dict[str, Any]:
    """Fingerprint every COCO image, guard candidate groups, and write splits."""

    annotation_path = coco_root / "annotations.json"
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = sorted(payload["images"], key=lambda item: int(item["id"]))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        fingerprints = list(
            executor.map(lambda record: _fingerprint(record, coco_root), images)
        )
    valid = [record for record in fingerprints if record["status"] == "ok"]
    union = _UnionFind([record["canonical_image_id"] for record in valid])

    exact_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in valid:
        exact_groups[record["sha256"]].append(record)
    exact_duplicate_groups = 0
    for members in exact_groups.values():
        if len(members) > 1:
            exact_duplicate_groups += 1
            anchor = members[0]["canonical_image_id"]
            for member in members[1:]:
                union.union(anchor, member["canonical_image_id"])

    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    possible_pairs: set[tuple[int, int]] = set()
    band_count = candidate_distance + 1
    for index, record in enumerate(valid):
        keys = _bands(record["hash_value"], band_count)
        prior: set[int] = set()
        for key in keys:
            prior.update(buckets[key])
        for other_index in prior:
            possible_pairs.add((other_index, index))
        for key in keys:
            buckets[key].append(index)

    candidate_pairs: list[dict[str, Any]] = []
    for left_index, right_index in sorted(possible_pairs):
        left = valid[left_index]
        right = valid[right_index]
        distance = (left["hash_value"] ^ right["hash_value"]).bit_count()
        if distance > candidate_distance:
            continue
        left_ratio = left["width"] / left["height"]
        right_ratio = right["width"] / right["height"]
        ratio_delta = abs(left_ratio - right_ratio) / max(left_ratio, right_ratio)
        if ratio_delta > 0.03:
            continue
        strength = "strong" if distance <= strong_distance else "review_guard"
        union.union(left["canonical_image_id"], right["canonical_image_id"])
        candidate_pairs.append(
            {
                "left_image_id": left["canonical_image_id"],
                "left_dataset": left["dataset_name"],
                "right_image_id": right["canonical_image_id"],
                "right_dataset": right["dataset_name"],
                "hamming_distance": distance,
                "relative_aspect_ratio_delta": round(ratio_delta, 8),
                "strength": strength,
                "cross_dataset": left["dataset_name"] != right["dataset_name"],
            }
        )

    cluster_members: dict[str, list[str]] = defaultdict(list)
    fingerprint_by_id = {
        record["canonical_image_id"]: record for record in valid
    }
    for record in valid:
        cluster_members[union.find(record["canonical_image_id"])].append(
            record["canonical_image_id"]
        )
    group_for: dict[str, str] = {}
    duplicate_clusters = []
    for members in cluster_members.values():
        members = sorted(members)
        if len(members) > 1:
            group_id = f"duplicate_guard:{members[0]}"
            duplicate_clusters.append({"group_id": group_id, "image_ids": members})
        else:
            fingerprint = fingerprint_by_id[members[0]]

            group_id = f"sha256:{fingerprint['sha256']}"
        for image_id in members:
            group_for[image_id] = group_id

    annotation_counts = Counter(
        int(annotation["image_id"]) for annotation in payload["annotations"]
    )
    requested_split: dict[str, str] = {}
    image_by_canonical = {image["canonical_image_id"]: image for image in images}
    for image in images:
        if not annotation_counts[int(image["id"])]:
            requested_split[image["canonical_image_id"]] = "unlabeled"
        elif image.get("source_split") == "validation":
            requested_split[image["canonical_image_id"]] = "validation"
        else:
            requested_split[image["canonical_image_id"]] = "train"

    split_priority = {"unlabeled": 0, "train": 1, "validation": 2}
    group_split: dict[str, str] = {}
    for image_id, group_id in group_for.items():
        proposed = requested_split[image_id]
        current = group_split.get(group_id, "unlabeled")
        if split_priority[proposed] > split_priority[current]:
            group_split[group_id] = proposed
    for image in images:
        image_id = image["canonical_image_id"]
        group_id = group_for.get(image_id, f"image:{image_id}")
        image["leakage_group_id"] = group_id
        image["split"] = group_split.get(group_id, requested_split[image_id])

    output_dir.mkdir(parents=True, exist_ok=True)
    pair_path = output_dir / "candidate_pairs.csv"
    with pair_path.with_suffix(".csv.tmp").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = [
            "left_image_id", "left_dataset", "right_image_id", "right_dataset",
            "hamming_distance", "relative_aspect_ratio_delta", "strength", "cross_dataset",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(candidate_pairs)
    os.replace(pair_path.with_suffix(".csv.tmp"), pair_path)

    registry_path = output_dir / "image_fingerprints.csv"
    with registry_path.with_suffix(".csv.tmp").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = [
            "image_id", "canonical_image_id", "dataset_name", "file_name", "status",
            "sha256", "dhash128", "width", "height", "leakage_group_id",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in fingerprints:
            row = {key: record.get(key) for key in fields}
            row["leakage_group_id"] = group_for.get(record["canonical_image_id"])
            writer.writerow(row)
    os.replace(registry_path.with_suffix(".csv.tmp"), registry_path)

    split_counts: dict[str, dict[str, int]] = {}
    for split in ("train", "validation", "unlabeled"):
        split_images = [image for image in images if image["split"] == split]
        split_image_ids = {int(image["id"]) for image in split_images}
        split_annotations = [
            annotation
            for annotation in payload["annotations"]
            if int(annotation["image_id"]) in split_image_ids
        ]
        split_payload = {
            "info": {**payload["info"], "split": split},
            "images": split_images,
            "annotations": split_annotations,
            "categories": payload["categories"],
        }
        split_path = coco_root / f"instances_{split}.json"
        temporary = split_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(split_payload, separators=(",", ":")), encoding="utf-8"
        )
        os.replace(temporary, split_path)
        split_counts[split] = {
            "images": len(split_images),
            "annotations": len(split_annotations),
        }

    temporary_annotations = annotation_path.with_suffix(".json.tmp")
    temporary_annotations.write_text(
        json.dumps(payload, separators=(",", ":")), encoding="utf-8"
    )
    os.replace(temporary_annotations, annotation_path)

    clusters_path = output_dir / "duplicate_guard_clusters.json"
    clusters_path.write_text(
        json.dumps(duplicate_clusters, indent=2, sort_keys=True) + os.linesep,
        encoding="utf-8",
    )
    summary = {
        "coco_root": str(coco_root.resolve()),
        "images": len(images),
        "annotations": len(payload["annotations"]),
        "fingerprinted_images": len(valid),
        "error_images": len(fingerprints) - len(valid),
        "exact_duplicate_group_count": exact_duplicate_groups,
        "perceptual_candidate_pair_count": len(candidate_pairs),
        "strong_pair_count": sum(pair["strength"] == "strong" for pair in candidate_pairs),
        "review_guard_pair_count": sum(
            pair["strength"] == "review_guard" for pair in candidate_pairs
        ),
        "cross_dataset_candidate_pair_count": sum(
            pair["cross_dataset"] for pair in candidate_pairs
        ),
        "duplicate_guard_cluster_count": len(duplicate_clusters),
        "duplicate_guard_clusters_path": str(clusters_path.resolve()),
        "splits": split_counts,
        "policy": "exact, strong, and review-candidate pairs are kept within one split",
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + os.linesep,
        encoding="utf-8",
    )
    return summary
