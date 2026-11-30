"""Figure 8 (FDI-charting paper): qualitative examples and a failure case on the internal test set.

Selection rule, fixed before looking at any picture: among the fully referenced internal-test radiographs, with
numpy seed 20261103, draw (a, b) two where the alignment is fully correct and fusion is not, (c) one where both
are fully correct, and (d) one where the alignment is wrong. Karachi-OPG250 images are not shown (burned-in text),
and no reader-study image is in the internal test set.

  --extract  (cloud) read ana/scored_all.pkl + the frozen-model cache, pick the four images, write --data JSON
  (default)  draw from --data and the radiographs under --image-root

    python scripts/figures/fig8_examples.py --data outputs/runbooks/gap_alignment/fig8_examples.json \
        --image-root datasets/derived/unified_coco/v0.1.0 --out manuscript/figures/fig8_examples
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MM = 1 / 25.4
INK, MUTED = "#222222", "#555555"
OK, WRONG, FUSION = "#009E73", "#CC79A7", "#0072B2"


def extract(args):
    import pickle
    import numpy as np
    S = pickle.load(open(args.scored, "rb"))["test265"]
    rows = pickle.load(open(args.rows, "rb"))
    by_id = {int(r["item"]["image"]["id"]): r for r in rows}
    def full(img):
        a = [s for s in img["slots"] if s["assessable"]]
        return len(a) == 32, all(s["correct"] for s in a)
    cand = {"gap_only": [], "both": [], "gap_wrong": []}
    for g, f in zip(S["gap"], S["fused"]):
        cg, okg = full(g); _, okf = full(f)
        if not cg:
            continue
        key = "gap_only" if okg and not okf else "both" if okg and okf else "gap_wrong" if not okg else None
        if key:
            cand[key].append(g["image_id"])
    rng = np.random.default_rng(20261103)
    pick = [("a", "alignment correct, fusion wrong", int(x)) for x in rng.choice(sorted(cand["gap_only"]), 2, replace=False)]
    pick.append(("c", "both correct", int(rng.choice(sorted(cand["both"])))))
    pick.append(("d", "alignment wrong (failure case)", int(rng.choice(sorted(cand["gap_wrong"])))))
    pick[1] = ("b",) + pick[1][1:]
    gi = {x["image_id"]: x for x in S["gap"]}
    fi = {x["image_id"]: x for x in S["fused"]}
    out = []
    for letter, kind, iid in pick:
        it = by_id[iid]["item"]
        ref_ptr = [int(v) for v in it["targets"]["pointer"]]
        teeth = []
        for k, s in enumerate(it["structures"]):
            ref = next((fdi for fdi, p in zip([x["fdi"] for x in gi[iid]["slots"]], ref_ptr) if p == k + 1), None)
            g = next((x for x in gi[iid]["slots"] if x["token"] == k), None)
            f = next((x for x in fi[iid]["slots"] if x["token"] == k), None)
            teeth.append({"bbox": s["bbox"], "label": s["label"], "reference": ref,
                          "alignment": g["fdi"] if g else None, "alignment_correct": bool(g["correct"]) if g else ref is None,
                          "fusion": f["fdi"] if f else None})
        absent = lambda img: [x["fdi"] for x in img["slots"] if x["token"] is None and x["occupancy"] == "absent"]
        out.append({"panel": letter, "kind": kind, "image_id": iid, "file_name": it["image"]["file_name"],
                    "source": it["image"].get("dataset_name"), "size": [it["image"]["width"], it["image"]["height"]],
                    "teeth": teeth, "reference_absent": [x["fdi"] for x in gi[iid]["slots"] if x["reference_absent"]],
                    "alignment_absent": absent(gi[iid]), "fusion_absent": absent(fi[iid]),
                    "alignment_wrong_slots": [x["fdi"] for x in gi[iid]["slots"] if x["assessable"] and not x["correct"]],
                    "fusion_wrong_slots": [x["fdi"] for x in fi[iid]["slots"] if x["assessable"] and not x["correct"]],
                    "candidates": {k: len(v) for k, v in cand.items()}})
    Path(args.data).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for o in out:
        print(o["panel"], o["kind"], o["image_id"], o["source"], "gap wrong", o["alignment_wrong_slots"], "fusion wrong", o["fusion_wrong_slots"])


def plot(data, image_root: Path, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Rectangle
    from PIL import Image, ImageOps

    font = next((f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
                 if any(f == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(180 * MM, 128 * MM))
    pos = [(0.005, 0.53), (0.505, 0.53), (0.005, 0.045), (0.505, 0.045)]
    for (x0, y0), d in zip(pos, data):
        ax = fig.add_axes((x0, y0, 0.49, 0.40))
        with Image.open(image_root / d["file_name"]) as im:
            im = ImageOps.grayscale(im)
            W, H = im.size
            xs = [t["bbox"][0] for t in d["teeth"]] + [t["bbox"][0] + t["bbox"][2] for t in d["teeth"]]
            ys = [t["bbox"][1] for t in d["teeth"]] + [t["bbox"][1] + t["bbox"][3] for t in d["teeth"]]
            pad = 0.04 * W
            box = (max(0, min(xs) - pad), max(0, min(ys) - pad), min(W, max(xs) + pad), min(H, max(ys) + pad))
            crop = im.crop(tuple(int(v) for v in box))
        ax.imshow(crop, cmap="gray", extent=(box[0], box[2], box[3], box[1]))
        for t in d["teeth"]:
            x, y, w, h = t["bbox"]
            col = OK if t["alignment_correct"] else WRONG
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=col, lw=0.7))
            num = t["alignment"] or t["reference"] or t["fusion"]
            upper = (num // 10 in (1, 2)) if num else (y + h / 2) < (box[1] + box[3]) / 2
            ty = y - 0.012 * H if upper else y + h + 0.012 * H
            if t["alignment"] is not None:
                ax.text(x + w / 2, ty, str(t["alignment"]), ha="center", va="bottom" if upper else "top", fontsize=4.6,
                        color="white", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.12", fc=col, ec="none"))
            if t["fusion"] is not None and t["fusion"] != t["alignment"]:
                ty2 = ty - 0.045 * H if upper else ty + 0.045 * H
                ax.text(x + w / 2, ty2, f"F {t['fusion']}", ha="center", va="bottom" if upper else "top",
                        fontsize=5.4, color="white", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.12", fc=FUSION, ec="none"))
        ax.set_xlim(box[0], box[2]); ax.set_ylim(box[3], box[1]); ax.axis("off")
        ga_w, fu_w = d["alignment_wrong_slots"], d["fusion_wrong_slots"]
        ax.text(0.0, 1.075, d["panel"], transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
        ax.text(0.045, 1.08, f"{d['kind'].capitalize()}  ({d['source']})", transform=ax.transAxes, fontsize=7.4,
                fontweight="bold", va="bottom")
        line = (f"alignment wrong: {', '.join(map(str, ga_w)) or 'none'}    "
                f"fusion wrong: {', '.join(map(str, fu_w)) or 'none'}")
        ax.text(0.0, 1.01, line, transform=ax.transAxes, fontsize=6.6, color=MUTED, va="bottom")
        ax.text(0.0, -0.015, "absent in reference: " + (", ".join(map(str, d["reference_absent"])) or "none"),
                transform=ax.transAxes, fontsize=6.4, color=MUTED, va="top")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=OK, label="alignment number correct"), Patch(color=WRONG, label="alignment wrong"),
                        Patch(color=FUSION, label="F n: fusion's number where it differs")],
               loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.005))
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {"dpi": 300}), (".png", {"dpi": 400})):
        fig.savefig(out.with_suffix(ext), **kw)
    print(f"font={font}; wrote {out}.pdf/.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--extract", action="store_true")
    p.add_argument("--scored", type=Path)
    p.add_argument("--rows", type=Path)
    p.add_argument("--data", type=Path, default=Path("outputs/runbooks/gap_alignment/fig8_examples.json"))
    p.add_argument("--image-root", type=Path, default=Path("datasets/derived/unified_coco/v0.1.0"))
    p.add_argument("--out", type=Path, default=Path("manuscript/figures/fig8_examples"))
    a = p.parse_args()
    if a.extract:
        extract(a)
    else:
        plot(json.loads(a.data.read_text(encoding="utf-8")), a.image_root, a.out)


if __name__ == "__main__":
    main()
