"""Near-duplicate check of an external set against every development image (protocol section 4).

64-bit perceptual hash (grayscale, 32x32 area resize, 2-D DCT, top-left 8x8 without DC, median threshold).
Pairs with Hamming distance <= 8 are listed for visual inspection; confirmed duplicates are excluded before scoring.

    python scripts/near_duplicate_check.py --external datasets/derived/inredd_pan924/v1/images \
        --development datasets/derived/unified_coco/v0.1.0/images datasets/derived/aku_opg250/v0.1.1/images \
                      datasets/dental_charting_fdi_normals_doctor datasets/doctor_annotation_batch2 \
        --out outputs/runbooks/external_inredd/near_duplicates.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
N = 32
_k = np.arange(N)
DCT = np.sqrt(2 / N) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / (2 * N))
DCT[0] /= np.sqrt(2)


def phash(path: Path) -> int:
    with Image.open(path) as im:
        if im.mode.startswith("I;16") or im.mode == "I":
            a = np.asarray(im, dtype=np.float64)
            im = Image.fromarray((255 * (a - a.min()) / max(a.max() - a.min(), 1)).astype(np.uint8))
        g = np.asarray(im.convert("L").resize((N, N), Image.BOX), dtype=np.float64)
    d = DCT @ g @ DCT.T
    block = d[:8, :8].flatten()[1:]
    bits = block > np.median(block)
    return int("".join("1" if b else "0" for b in bits), 2)


def collect(roots):
    return sorted(p for r in roots for p in Path(r).rglob("*") if p.suffix.lower() in EXT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--external", nargs="+", required=True)
    ap.add_argument("--development", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-distance", type=int, default=8)
    a = ap.parse_args()
    ext, dev = collect(a.external), collect(a.development)
    print(f"external images: {len(ext)}, development images: {len(dev)}", flush=True)
    he = np.array([phash(p) for p in ext], dtype=np.uint64)
    hd = np.array([phash(p) for p in dev], dtype=np.uint64)
    rows = []
    for i, h in enumerate(he):
        x = np.bitwise_xor(hd, h)
        dist = np.array([bin(int(v)).count("1") for v in x])
        for j in np.nonzero(dist <= a.max_distance)[0]:
            rows.append((str(ext[i]), str(dev[j]), int(dist[j])))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["external_image", "development_image", "hamming", "confirmed_duplicate (fill in: yes/no)"])
        w.writerows(sorted(rows, key=lambda r: r[2]))
    print(f"candidate pairs (Hamming <= {a.max_distance}): {len(rows)}; external images involved: "
          f"{len({r[0] for r in rows})}. Written to {a.out}")


if __name__ == "__main__":
    main()
