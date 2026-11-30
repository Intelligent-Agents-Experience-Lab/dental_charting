#!/usr/bin/env python3
"""Convert the first OPG public datasets into canonical JSONL manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from opg_radchart.data.hitl_adapter import convert_hitl_teeth_segmentation  # noqa: E402

from opg_radchart.data.adapters import (  # noqa: E402
    ConversionError,
    convert_akudental,
    convert_dentex,
    convert_dual_labeled,
    convert_oralxrays9,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        choices=("all", "dual", "akudental", "dentex", "oralxrays9", "hitl"),
        help="Dataset adapter to run",
    )
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "datasets")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "derived" / "canonical",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    requested = (
        (("dual", "akudental", "dentex", "oralxrays9", "hitl") if args.dataset == "all" else (args.dataset,))
    )
    summaries: dict[str, object] = {}
    try:
        for dataset in requested:
            if dataset == "dual":
                summaries[dataset] = convert_dual_labeled(
                    args.root / "a_dual_labels", args.output_root
                )
            elif dataset == "akudental":
                summaries[dataset] = convert_akudental(
                    args.root / "AKUDENTAL-main", args.output_root
                )
            elif dataset == "dentex":
                summaries[dataset] = convert_dentex(args.root / "DENTEX", args.output_root)
            elif dataset == "oralxrays9":
                summaries[dataset] = convert_oralxrays9(
                    args.root / "CVPR 2025" / "OralXrays-9", args.output_root
                )
            elif dataset == "hitl":
                summaries[dataset] = convert_hitl_teeth_segmentation(
                    args.root / "humansintheloop_teeth-segmentation-on-dental-x-ray-images",
                    args.output_root,
                )
    except ConversionError as exc:
        print(f"Conversion failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summaries, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

