"""Perceptual duplicate candidates for locally extracted canonical images."""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


HASH_WIDTH = 16
HASH_HEIGHT = 8
HASH_BITS = HASH_WIDTH * HASH_HEIGHT


def difference_hash(path: Path) -> tuple[int, int, int]:
    """Return a 128-bit horizontal dHash plus original width and height."""

    with Image.open(path) as image:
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
            value = (value << 1) | (pixels[offset + x] > pixels[offset + x + 1])
    return value, width, height


class _UnionFind:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            keep, merge = sorted((left_root, right_root))
            self.parent[merge] = keep


def _local_manifest_records(canonical_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for images_path in sorted(canonical_root.rglob("images.jsonl")):
        summary = json.loads(
            (images_path.parent / "summary.json").read_text(encoding="utf-8")
        )
        source_root = Path(summary["source_root"])
        with images_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                image = json.loads(line)
                source_path = str(image["source_image_path"])
                if source_path.startswith("zip://"):
                    continue
                records.append(
                    {
                        "dataset_name": image["dataset_name"],
                        "image_id": image["image_id"],
                        "path": source_root / Path(source_path),
                    }
                )
    return records


def _hash_record(record: dict[str, Any]) -> dict[str, Any]:
    result = dict(record)
    try:
        value, width, height = difference_hash(record["path"])
        result.update(
            {
                "status": "ok",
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
                "dhash128": None,
                "hash_value": None,
                "width": None,
                "height": None,
            }
        )
    return result


def _bands(value: int, count: int) -> list[tuple[int, int]]:
    base, remainder = divmod(HASH_BITS, count)
    result = []
    shift = 0
    for index in range(count):
        width = base + (1 if index < remainder else 0)
        mask = (1 << width) - 1
        result.append((index, (value >> shift) & mask))
        shift += width
    return result


def audit_perceptual_duplicates(
    canonical_root: Path,
    output_dir: Path,
    *,
    strong_distance: int = 4,
    candidate_distance: int = 8,
    workers: int = 4,
) -> dict[str, Any]:
    """Find strong and review-level visual duplicate candidates by dHash."""

    if not 0 <= strong_distance <= candidate_distance < HASH_BITS:
        raise ValueError("Invalid perceptual distance thresholds")
    records = _local_manifest_records(canonical_root)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        hashed = list(executor.map(_hash_record, records))
    valid = [record for record in hashed if record["status"] == "ok"]

    band_count = candidate_distance + 1
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    candidate_pairs: set[tuple[int, int]] = set()
    for index, record in enumerate(valid):
        keys = _bands(record["hash_value"], band_count)
        prior: set[int] = set()
        for key in keys:
            prior.update(buckets[key])
        for other_index in prior:
            candidate_pairs.add((other_index, index))
        for key in keys:
            buckets[key].append(index)

    pairs: list[dict[str, Any]] = []
    union = _UnionFind([record["image_id"] for record in valid])
    for left_index, right_index in sorted(candidate_pairs):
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
        strength = "strong" if distance <= strong_distance else "review"
        if strength == "strong":
            union.union(left["image_id"], right["image_id"])
        pairs.append(
            {
                "left_image_id": left["image_id"],
                "left_dataset": left["dataset_name"],
                "right_image_id": right["image_id"],
                "right_dataset": right["dataset_name"],
                "hamming_distance": distance,
                "relative_aspect_ratio_delta": round(ratio_delta, 8),
                "strength": strength,
                "cross_dataset": left["dataset_name"] != right["dataset_name"],
            }
        )

    groups: dict[str, list[str]] = defaultdict(list)
    for record in valid:
        groups[union.find(record["image_id"])].append(record["image_id"])
    strong_groups = [
        {"group_id": f"dhash:{min(members)}", "image_ids": sorted(members)}
        for members in groups.values()
        if len(members) > 1
    ]
    strong_groups.sort(key=lambda group: group["group_id"])

    output_dir.mkdir(parents=True, exist_ok=True)
    pair_path = output_dir / "candidate_pairs.csv"
    temporary_csv = pair_path.with_suffix(".csv.tmp")
    fieldnames = list(pairs[0]) if pairs else [
        "left_image_id", "left_dataset", "right_image_id", "right_dataset",
        "hamming_distance", "relative_aspect_ratio_delta", "strength", "cross_dataset",
    ]
    with temporary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(pairs)
    os.replace(temporary_csv, pair_path)

    summary = {
        "canonical_root": str(canonical_root.resolve()),
        "candidate_pairs_path": str(pair_path.resolve()),
        "records": len(records),
        "hashed_records": len(valid),
        "error_records": len(records) - len(valid),
        "strong_distance": strong_distance,
        "candidate_distance": candidate_distance,
        "strong_pair_count": sum(pair["strength"] == "strong" for pair in pairs),
        "review_pair_count": sum(pair["strength"] == "review" for pair in pairs),
        "cross_dataset_pair_count": sum(pair["cross_dataset"] for pair in pairs),
        "strong_groups": strong_groups,
        "strong_group_count": len(strong_groups),
        "policy": "strong groups must remain in one split; review pairs require confirmation",
    }
    summary_path = output_dir / "summary.json"
    temporary_json = summary_path.with_suffix(".json.tmp")
    temporary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + os.linesep,
        encoding="utf-8",
    )
    os.replace(temporary_json, summary_path)
    return summary
