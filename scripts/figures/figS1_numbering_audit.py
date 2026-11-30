"""Supplementary Figure S1: numbered teeth per image, by source (the DENTEX audit).

Step 1 (data machine, standard library only) counts distinct FDI numbers on
tooth_instance annotations per image and writes a small JSON:

    python scripts/figures/figS1_numbering_audit.py --coco datasets/derived/fdi_head/v0.1.0/instances_train.json \
        --counts manuscript/figures/data/figS1_counts.json --no-plot

Step 2 plots from that JSON (values are computed, never typed):

    python scripts/figures/figS1_numbering_audit.py --counts manuscript/figures/data/figS1_counts.json \
        --out manuscript/figures/figS1_numbering_audit

Single column, 85 x 62 mm.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

GROUPS = [("AKUDENTAL", None, "AKU"), ("Dual-labeled", None, "Dual-labelled"),
          ("HITL Teeth Segmentation", None, "HITL"), ("DENTEX", "enumeration", "DENTEX numbering subset"),
          ("DENTEX", "disease", "DENTEX diagnosis subset")]


def group_of(image: dict) -> str | None:
    subset = str(image.get("source_subset") or "").lower()
    for dataset, key, label in GROUPS:
        if image.get("dataset_name") != dataset:
            continue
        if key is None:
            return label
        if key == "disease" and ("disease" in subset or "diagnosis" in subset):
            return label
        if key == "enumeration" and not ("disease" in subset or "diagnosis" in subset):
            return label
    return None


def compute(coco_path: Path) -> dict:
    with coco_path.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)
    numbers = defaultdict(set)
    for ann in coco["annotations"]:
        if ann.get("canonical_label") == "tooth_instance" and ann.get("fdi") is not None:
            numbers[ann["image_id"]].add(int(ann["fdi"]))
    per_group = defaultdict(list)
    for image in coco["images"]:
        group = group_of(image)
        if group is not None:
            per_group[group].append(len(numbers.get(image["id"], ())))
    return {"source": str(coco_path).replace("\\", "/"), "definition": "distinct FDI numbers on tooth_instance "
            "annotations per image", "groups": {label: per_group[label] for _, _, label in GROUPS}}


def plot(counts: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager

    mm = 1 / 25.4
    font = next((f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
                 if any(f == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.spines.top": False,
                         "axes.spines.right": False})
    labels = [label for _, _, label in GROUPS]
    fig = plt.figure(figsize=(85 * mm, 62 * mm))
    ax = fig.add_axes((0.34, 0.17, 0.50, 0.78))
    rng = np.random.default_rng(0)
    for row, label in enumerate(labels):
        values = np.asarray(counts["groups"][label], dtype=float)
        color = "#D55E00" if "diagnosis" in label else "#777777"
        y = len(labels) - 1 - row
        ax.scatter(values + rng.uniform(-0.25, 0.25, len(values)), y + rng.uniform(-0.22, 0.22, len(values)),
                   s=2, color=color, alpha=0.3, lw=0, zorder=2)
        ax.boxplot([values], positions=[y], orientation="horizontal", widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="none", edgecolor=color, lw=0.8),
                   medianprops=dict(color=color, lw=1.3), whiskerprops=dict(color=color, lw=0.6),
                   capprops=dict(color=color, lw=0.6), zorder=3)
        ax.text(33.5, y, f"median {statistics.median(values.tolist()):g}\nn = {len(values):,}", fontsize=5.4,
                va="center", ha="left", color=color, linespacing=1.0, clip_on=False)
    ax.set_yticks(range(len(labels)), labels[::-1])
    for tick, label in zip(ax.get_yticklabels(), labels[::-1]):
        if "diagnosis" in label:
            tick.set_color("#D55E00")
    ax.set_xlim(0, 32.5)
    ax.set_xticks([0, 8, 16, 24, 32])
    ax.set_xlabel("numbered teeth per image", labelpad=1.5)
    ax.xaxis.grid(True, color="#E5E5E5", lw=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, pad=1.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 600})):
        fig.savefig(out.with_suffix(ext), **kw)
    print(f"font={font}; wrote {out}.pdf/.svg/.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco", type=Path, help="FDI-head COCO file; if given, counts are recomputed")
    parser.add_argument("--counts", type=Path, default=Path("manuscript/figures/data/figS1_counts.json"))
    parser.add_argument("--out", type=Path, default=Path("manuscript/figures/figS1_numbering_audit"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.coco:
        counts = compute(args.coco)
        args.counts.parent.mkdir(parents=True, exist_ok=True)
        args.counts.write_text(json.dumps(counts), encoding="utf-8")
        for label, values in counts["groups"].items():
            print(f"{label}: n={len(values)} median={statistics.median(values) if values else 'NA'}")
    else:
        counts = json.loads(args.counts.read_text(encoding="utf-8"))
    if not args.no_plot:
        plot(counts, args.out)


if __name__ == "__main__":
    main()
