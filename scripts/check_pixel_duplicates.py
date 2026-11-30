"""Pixel-level duplicate check between a study image list and training/selection files.

Perceptual hashes are unreliable on panoramic radiographs because every image shares
the same arch layout (Rehan et al., arXiv 2609.21628). This check uses:

1. exact SHA-256 of the image bytes;
2. Pearson correlation of high-pass-filtered grayscale thumbnails, so that the shared
   anatomy is removed and only image-specific detail is compared, against both the
   original and the horizontally mirrored reference image.

Every study image gets its best match. Pairs at or above --flag are reported as
duplicates; pairs between --review and --flag are listed for visual review.

    python scripts/check_pixel_duplicates.py --study datasets/derived/reader_study/v1/study_images.json \
        --image-root datasets/derived/unified_coco/v0.1.0 \
        --reference datasets/derived/unified_coco/v0.1.1/instances_train_heldout.json \
        --reference datasets/derived/unified_coco/v0.1.1/instances_calibration.json \
        --output datasets/derived/reader_study/v1/pixel_duplicate_check.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

SIZE = (256, 128)


def signature(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        g = im.convert("L").resize(SIZE, Image.Resampling.BILINEAR)
    low = g.filter(ImageFilter.GaussianBlur(radius=6))
    high = np.asarray(g, dtype=np.float32) - np.asarray(low, dtype=np.float32)
    return high


def normalise(x: np.ndarray) -> np.ndarray:
    v = x.reshape(-1).astype(np.float64)
    v -= v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def load_reference(paths, image_root):
    items = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for im in payload["images"]:
            items.append({"file": Path(path).name, "image_id": im["id"], "file_name": im["file_name"],
                          "dataset_name": im.get("dataset_name")})
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--flag", type=float, default=0.90)
    parser.add_argument("--review", type=float, default=0.75)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    study = json.loads(args.study.read_text(encoding="utf-8"))
    reference = load_reference(args.reference, args.image_root)
    study_hash = {}
    s_sig = []
    for rec in study:
        path = args.image_root / rec["file_name"]
        study_hash[hashlib.sha256(path.read_bytes()).hexdigest()] = rec["study_id"]
        s_sig.append(normalise(signature(path)))
    S = np.stack(s_sig)
    best = np.full(len(study), -1.0)
    best_ref = [None] * len(study)
    exact = []
    batch, metas = [], []

    def flush():
        if not batch:
            return
        R = np.stack(batch)
        C = S @ R.T                                    # [study, 2*batch]
        k = C.argmax(1)
        for i, j in enumerate(k):
            if C[i, j] > best[i]:
                best[i] = C[i, j]
                best_ref[i] = metas[j]
        batch.clear(); metas.clear()

    for n, ref in enumerate(reference, 1):
        path = args.image_root / ref["file_name"]
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in study_hash:
            exact.append({"study_id": study_hash[digest], **ref})
        sig = signature(path)
        batch.append(normalise(sig)); metas.append({**ref, "mirrored": False})
        batch.append(normalise(sig[:, ::-1])); metas.append({**ref, "mirrored": True})
        if len(batch) >= 1024:
            flush()
        if n % 1000 == 0:
            print(f"compared {n}/{len(reference)} reference images", flush=True)
    flush()

    sha_by_study = {v: k for k, v in study_hash.items()}
    rows = [{"study_id": rec["study_id"], "stratum": rec["stratum"], "image_sha256": sha_by_study.get(rec["study_id"]),
             "best_correlation": round(float(c), 4),
             "best_match": m} for rec, c, m in zip(study, best, best_ref)]
    flagged = [r for r in rows if r["best_correlation"] >= args.flag]
    review = [r for r in rows if args.review <= r["best_correlation"] < args.flag]
    values = np.array([r["best_correlation"] for r in rows])
    report = {"study_images": len(study), "reference_images": len(reference),
              "reference_files": [str(p) for p in args.reference],
              "method": "sha256 + Pearson correlation of high-pass (Gaussian r=6) 256x128 thumbnails, original and mirrored",
              "thresholds": {"flag": args.flag, "review": args.review},
              "exact_hash_matches": exact, "flagged": flagged, "review": review,
              "best_correlation_quantiles": {q: round(float(np.quantile(values, q)), 4) for q in (0.5, 0.9, 0.99, 1.0)},
              "all": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in report.items() if k != "all"}, indent=2))


if __name__ == "__main__":
    main()
