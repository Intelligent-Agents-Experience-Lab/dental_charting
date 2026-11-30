#!/usr/bin/env python3
"""Build an exact-byte duplicate registry from canonical image manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from opg_radchart.data.dedup import audit_exact_duplicates  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-root",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "derived" / "canonical",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "duplicate_audit" / "latest",
    )
    parser.add_argument(
        "--include-zip-members",
        action="store_true",
        help="Also stream and hash images stored inside ZIP files (slow).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = audit_exact_duplicates(
        args.canonical_root,
        args.output_dir,
        include_zip_members=args.include_zip_members,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not summary["error_records"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
