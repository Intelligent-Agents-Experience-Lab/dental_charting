#!/usr/bin/env python3
"""Export canonical OPG records into one unified COCO dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from opg_radchart.data.coco_export import export_unified_coco  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-root",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "derived" / "canonical",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "derived" / "unified_coco" / "v0.1.0",
    )
    parser.add_argument(
        "--exact-registry",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "duplicate_audit" / "latest" / "exact_hash_registry.csv",
    )
    parser.add_argument(
        "--perceptual-summary",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "perceptual_duplicate_audit" / "latest" / "summary.json",
    )
    parser.add_argument("--no-materialize-images", action="store_true")
    args = parser.parse_args()
    summary = export_unified_coco(
        args.canonical_root,
        args.output_dir,
        exact_registry=args.exact_registry,
        perceptual_summary=args.perceptual_summary,
        materialize_images=not args.no_materialize_images,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
