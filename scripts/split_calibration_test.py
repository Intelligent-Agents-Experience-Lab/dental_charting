"""Split one COCO annotation file into calibration and test partitions.

Whole leakage groups move together, stratified by source dataset. Refuses to
overwrite outputs. Use it on data never used for training or model selection;
the guarantee from ``calibrate_chart_risk.py`` assumes calibration and test are
exchangeable, and is only clinically meaningful on an independent cohort.

    python scripts/split_calibration_test.py --annotations <held-out>.json \
        --output-dir datasets/derived/risk_control/v0.1.0 --test-fraction 0.5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opg_radchart.evaluation.integrity import assert_disjoint, connected_image_groups


def group_key(image):
    return image.get("leakage_group_id") or image.get("duplicate_group_id") or f"image:{image['id']}"


def split(payload, test_fraction, seed):
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be in (0,1)")
    components = connected_image_groups(payload["images"])
    if len(components) < 2:
        raise ValueError("At least two independent identity groups are required")
    by_source = defaultdict(list)
    for component in components:
        # A component crossing sources is kept intact in its own source stratum.
        sources = tuple(sorted({str(im.get("dataset_name", "unknown")) for im in component}))
        by_source[sources].append(component)
    rng = random.Random(seed)
    test_ids = set()
    for source in sorted(by_source):
        groups = sorted(by_source[source], key=lambda group: min(str(im["id"]) for im in group))
        rng.shuffle(groups)
        target = round(len(groups) * test_fraction)
        for group in groups[:target]:
            test_ids.update(im["id"] for im in group)
    # Small strata may round to zero; use one whole component, never split it.
    if not test_ids:
        test_ids.update(im["id"] for im in components[0])
    if len(test_ids) == len(payload["images"]):
        test_ids.difference_update(im["id"] for im in components[-1])
    out = {}
    for name, keep in (("calibration", lambda i: i not in test_ids), ("test", lambda i: i in test_ids)):
        images = [im for im in payload["images"] if keep(im["id"])]
        ids = {im["id"] for im in images}
        out[name] = {**{k: v for k, v in payload.items() if k not in ("images", "annotations")},
                     "images": images, "annotations": [a for a in payload["annotations"] if a["image_id"] in ids]}
    assert_disjoint({name: part["images"] for name, part in out.items()})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261023)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Output directory exists; partitions are immutable once created")
    raw = args.annotations.read_bytes()
    parts = split(json.loads(raw), args.test_fraction, args.seed)
    audit = assert_disjoint({name: part["images"] for name, part in parts.items()})
    args.output_dir.mkdir(parents=True)
    for name, payload in parts.items():
        (args.output_dir / f"instances_{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    provenance = {"source": str(args.annotations), "source_sha256": hashlib.sha256(raw).hexdigest(),
                  "seed": args.seed, "test_fraction": args.test_fraction,
                  "calibration_images": len(parts["calibration"]["images"]), "test_images": len(parts["test"]["images"]),
                  "group_rule": "Connected components of all patient, leakage, duplicate and hash identities across sources",
                  "identity_audit": audit}
    (args.output_dir / "split_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
