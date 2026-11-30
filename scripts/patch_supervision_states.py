"""Write a corrected copy of a frozen COCO release with fixed supervision states.

Only ``image["supervision"][field]`` changes for images matching a rule; image
ids, file names, splits, leakage groups and annotations are copied unchanged, so
existing partitions and checkpoints stay valid. The source release is never
modified, and the output directory must not exist. Image files are not copied;
point ``image_root`` at the source release.

Default rule (audit 2026-10-23; adapter fixed 2026-10-29): DENTEX subsets whose
name contains "disease" or "diagnosis" number only diseased teeth, so their
``fdi_slot`` state is P, not E. Releases built before the adapter fix still say E.

    python scripts/patch_supervision_states.py \
        --source datasets/derived/unified_coco/v0.1.0 --output datasets/derived/unified_coco/v0.1.1
    python scripts/patch_supervision_states.py \
        --source datasets/derived/fdi_head/v0.1.0 --output datasets/derived/fdi_head/v0.1.1
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

DEFAULT_RULES = [
    # Same matching rule as the adapter, the slot loader guard and
    # scripts/audit_publication_readiness.py: subset contains disease/diagnosis.
    {"dataset_name": "DENTEX", "subset_contains_any": ["disease", "diagnosis"],
     "field": "fdi_slot", "from": "E", "to": "P",
     "reason": "Only diseased teeth are numbered (median 5 numbered teeth vs 27-29 in fully numbered sources)."},
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def patch_payload(payload: dict, rules: list[dict]) -> Counter:
    changed: Counter = Counter()
    images = payload.get("images")
    if not isinstance(images, list):      # provenance files store image counts
        return changed
    for image in images:
        supervision = image.get("supervision")
        if not isinstance(supervision, dict):
            continue
        for k, rule in enumerate(rules):
            subset = str(image.get("source_subset", "")).lower()
            if (image.get("dataset_name") == rule["dataset_name"]
                    and any(token in subset for token in rule["subset_contains_any"])
                    and supervision.get(rule["field"]) == rule["from"]):
                supervision[rule["field"]] = rule["to"]
                changed[subset] += 1
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; releases are immutable")
    files = sorted(p for p in args.source.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No JSON files in {args.source}")
    args.output.mkdir(parents=True)
    report = {"source": str(args.source), "rules": DEFAULT_RULES, "image_root": str(args.source),
              "note": "Image files are not copied; use the source release as image_root.", "files": {}}
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        changed = patch_payload(payload, DEFAULT_RULES) if isinstance(payload, dict) else Counter()
        target = args.output / path.name
        if changed:
            target.write_text(json.dumps(payload), encoding="utf-8")
        else:
            target.write_bytes(path.read_bytes())
        report["files"][path.name] = {"source_sha256": sha256(path), "output_sha256": sha256(target),
                                      "images_changed": dict(changed)}
        print(f"{path.name}: {dict(report['files'][path.name]['images_changed'])}", flush=True)
    (args.output / "PATCH_PROVENANCE.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
