#!/usr/bin/env python3
"""Find likely recompressed or resized duplicates in canonical datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from opg_radchart.data.perceptual import audit_perceptual_duplicates  # noqa: E402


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
        default=PROJECT_ROOT / "outputs" / "perceptual_duplicate_audit" / "latest",
    )
    parser.add_argument("--strong-distance", type=int, default=4)
    parser.add_argument("--candidate-distance", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    summary = audit_perceptual_duplicates(
        args.canonical_root,
        args.output_dir,
        strong_distance=args.strong_distance,
        candidate_distance=args.candidate_distance,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not summary["error_records"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
