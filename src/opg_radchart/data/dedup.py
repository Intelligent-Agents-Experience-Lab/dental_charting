"""Exact-byte duplicate auditing for canonical image manifests."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, BinaryIO


CHUNK_SIZE = 4 * 1024 * 1024


def _sha256_stream(handle: BinaryIO) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    while chunk := handle.read(CHUNK_SIZE):
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def _hash_local(path: Path) -> tuple[str, int]:
    with path.open("rb") as handle:
        return _sha256_stream(handle)


def _parse_zip_uri(uri: str) -> tuple[Path, str]:
    payload = uri.removeprefix("zip://")
    archive, separator, member = payload.partition("!/")
    if not separator or not archive or not member:
        raise ValueError(f"Invalid zip URI: {uri}")
    return Path(archive), member


def _hash_zip_member(uri: str) -> tuple[str, int]:
    archive_path, member = _parse_zip_uri(uri)
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open(member) as handle:
            return _sha256_stream(handle)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def audit_exact_duplicates(
    canonical_root: Path,
    output_dir: Path,
    *,
    include_zip_members: bool = False,
) -> dict[str, Any]:
    """Hash canonical source images and assign leakage-safe exact-byte groups."""

    rows: list[dict[str, Any]] = []
    skipped_zip_members = 0
    for images_path in sorted(canonical_root.rglob("images.jsonl")):
        manifest_dir = images_path.parent
        summary = json.loads((manifest_dir / "summary.json").read_text(encoding="utf-8"))
        source_root = Path(summary["source_root"])
        for image in _read_jsonl(images_path):
            source_path = str(image["source_image_path"])
            row: dict[str, Any] = {
                "dataset_name": image["dataset_name"],
                "dataset_version": image["dataset_version"],
                "image_id": image["image_id"],
                "source_image_path": source_path,
                "status": "ok",
                "size_bytes": None,
                "sha256": None,
                "recommended_group_id": None,
                "duplicate_count": 0,
                "cross_dataset_duplicate": False,
            }
            try:
                if source_path.startswith("zip://"):
                    if not include_zip_members:
                        row["status"] = "skipped_zip_member"
                        skipped_zip_members += 1
                        rows.append(row)
                        continue
                    digest, size = _hash_zip_member(source_path)
                else:
                    path = source_root / Path(source_path)
                    if not path.is_file():
                        row["status"] = "missing"
                        rows.append(row)
                        continue
                    digest, size = _hash_local(path)
                row["sha256"] = digest
                row["size_bytes"] = size
                row["recommended_group_id"] = f"sha256:{digest}"
            except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
                row["status"] = f"error:{type(exc).__name__}"
            rows.append(row)

    by_digest: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["sha256"]:
            by_digest[row["sha256"]].append(row)
    duplicate_groups = []
    for digest, members in sorted(by_digest.items()):
        if len(members) < 2:
            continue
        datasets = sorted({member["dataset_name"] for member in members})
        for member in members:
            member["duplicate_count"] = len(members)
            member["cross_dataset_duplicate"] = len(datasets) > 1
        duplicate_groups.append(
            {
                "group_id": f"sha256:{digest}",
                "sha256": digest,
                "member_count": len(members),
                "datasets": datasets,
                "image_ids": sorted(member["image_id"] for member in members),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "exact_hash_registry.csv"
    temporary_csv = csv_path.with_suffix(".csv.tmp")
    fieldnames = list(rows[0]) if rows else ["image_id", "status"]
    with temporary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_csv, csv_path)

    summary = {
        "canonical_root": str(canonical_root.resolve()),
        "registry_path": str(csv_path.resolve()),
        "records": len(rows),
        "hashed_records": sum(row["status"] == "ok" for row in rows),
        "missing_records": sum(row["status"] == "missing" for row in rows),
        "error_records": sum(str(row["status"]).startswith("error:") for row in rows),
        "skipped_zip_members": skipped_zip_members,
        "duplicate_groups": duplicate_groups,
        "duplicate_group_count": len(duplicate_groups),
        "cross_dataset_duplicate_group_count": sum(
            len(group["datasets"]) > 1 for group in duplicate_groups
        ),
        "policy": "all records sharing sha256 must remain in one split",
    }
    summary_path = output_dir / "summary.json"
    temporary_json = summary_path.with_suffix(".json.tmp")
    temporary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + os.linesep,
        encoding="utf-8",
    )
    os.replace(temporary_json, summary_path)
    return summary
