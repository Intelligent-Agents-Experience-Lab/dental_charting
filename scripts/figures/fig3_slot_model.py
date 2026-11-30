"""Figure 3 (FDI-charting paper v3): per-position evidence and the gap-aware alignment (C2).

Drawn in code (no generative AI). The pointer heat map is a labelled illustration of the mechanism, not model
output. The detected structures are shown on a real internal-test radiograph (HITL Teeth Segmentation, image 3341,
lower right quadrant, reference boxes; tooth 46 is absent). Double column, 180 x 92 mm.

    python scripts/figures/fig3_slot_model.py --out manuscript/figures/fig3_slot_model
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

MM = 1 / 25.4
W, H = 180, 92
BLUE, ORANGE, GREY, VERM, SKY, GREEN = "#0072B2", "#E69F00", "#999999", "#D55E00", "#56B4E9", "#009E73"
INK, MUTED, PANEL = "#222222", "#555555", "#F5F7FA"
for family in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"):
    if any(family == f.name for f in font_manager.fontManager.ttflist):
        FONT = family
        break
plt.rcParams.update({"font.family": FONT, "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})

UPPER = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]


def box(ax, x, y, w, h, ec=INK, fc="white", lw=0.6, r=1.5, z=1, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z, ls=ls))


def text(ax, x, y, s, size=7, weight="normal", color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, **kw)


def arrow(ax, p, q, color=INK, lw=0.75, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=1.6,head_width=0.9", mutation_scale=1, lw=lw,
                                 color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=5))


def implant_glyph(ax, cx, cy, h, color=INK):
    """Small threaded fixture: a tapered body with thread lines."""
    w = h * 0.42
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc="white", ec=color, lw=0.5, zorder=6))
    for k in range(1, 5):
        y = cy - h / 2 + k * h / 5
        ax.plot([cx - w / 2 - 0.25, cx + w / 2 + 0.25], [y, y], color=color, lw=0.4, zorder=7)


def structures(ax):
    import json
    from PIL import Image, ImageOps
    x0, x1 = 2, 35
    text(ax, (x0 + x1) / 2, 79, "Detected structures", size=7, weight="bold")
    d = next(x for x in json.loads(Path("outputs/runbooks/gap_alignment/fig8_examples.json").read_text(encoding="utf-8"))
             if x["image_id"] == 3341)
    teeth = sorted([t for t in d["teeth"] if t["reference"] in (48, 47, 45, 44, 43, 42)], key=lambda t: t["bbox"][0])
    xs = [t["bbox"][0] for t in teeth] + [t["bbox"][0] + t["bbox"][2] for t in teeth]
    ys = [t["bbox"][1] for t in teeth] + [t["bbox"][1] + t["bbox"][3] for t in teeth]
    with Image.open("datasets/derived/unified_coco/v0.1.0/images/" + Path(d["file_name"]).name) as im:
        im = ImageOps.grayscale(im)
        c = (min(xs) - 12, min(ys) - 12, max(xs) + 12, max(ys) + 12)
        crop = im.crop(tuple(int(v) for v in c))
    xl, xr, ytop = x0, x1, 74.5
    k = (xr - xl) / (c[2] - c[0])
    yb = ytop - (c[3] - c[1]) * k
    ax.imshow(crop, cmap="gray", extent=(xl, xr, yb, ytop), zorder=2, interpolation="bilinear")
    ax.add_patch(Rectangle((xl, yb), xr - xl, ytop - yb, fill=False, ec=GREY, lw=0.4, zorder=4))
    centres = []
    for t in teeth:
        x, y, w, h = t["bbox"]
        bx, by = xl + (x - c[0]) * k, ytop - (y - c[1] + h) * k
        ax.add_patch(Rectangle((bx, by), w * k, h * k, fill=False, ec="white", lw=0.5, zorder=3))
        centres.append(bx + w * k / 2)
    g0 = next(t for t in teeth if t["reference"] == 47); g1 = next(t for t in teeth if t["reference"] == 45)
    gx = xl + ((g0["bbox"][0] + g0["bbox"][2] + g1["bbox"][0]) / 2 - c[0]) * k
    text(ax, gx - 2.0, yb + 2.0, "46 absent", size=5.0, color="#FFD24D", weight="bold", zorder=5)
    text(ax, xl + 0.8, yb - 1.6, "lower right quadrant (one radiograph)", size=4.8, color=MUTED, ha="left")
    # tokens
    slots = [x0 + 5.0 + k * 4.6 for k in range(len(centres))]       # tokens evenly spaced, one per box
    for x, tx in zip(centres, slots):
        ax.add_patch(Rectangle((tx - 1.5, 40.0), 3.0, 3.0, fc=BLUE, ec="none", alpha=0.45, zorder=3))
        ax.plot([x, x, tx], [yb - 2.8, 46.0, 43.2], color=GREY, lw=0.4, zorder=2)
    ax.add_patch(Rectangle((x0 + 0.2, 33.0), 3.0, 3.0, fc=SKY, ec="none", zorder=3))
    text(ax, x0 + 4.2, 34.5, "learned null token", size=5.5, color=SKY, weight="bold", ha="left")
    text(ax, (x0 + x1) / 2, 47.0, "frozen features + geometry", size=5.3, color=MUTED,
         bbox=dict(fc="white", ec="none", pad=0.6), zorder=4)
    text(ax, (x0 + x1) / 2, 28.0, "structure tokens", size=5.8)
    return (x1, 38)


def encoder(ax, entry):
    x0, x1 = 39, 56
    box(ax, x0, 22, x1 - x0, 44, ec=INK, lw=0.6)
    text(ax, (x0 + x1) / 2, 50, "Transformer\nencoder", size=7, weight="bold", linespacing=1.1)
    text(ax, (x0 + x1) / 2, 38, "context over\nall structures\n(2 layers)", size=5.6, color=MUTED, linespacing=1.15)
    arrow(ax, entry, (x0, 38))
    return (x1, 38)


def decoder(ax, entry):
    x0, x1 = 61, 103
    text(ax, (x0 + x1) / 2, 79, "32 FDI slot queries", size=7, weight="bold")
    for row, fdis, y in ((0, UPPER, 72.5), (1, LOWER, 67.0)):
        for k, fdi in enumerate(fdis):
            x = x0 + 1.8 + k * 2.42 + (0.8 if k >= 8 else 0)
            ax.add_patch(Circle((x, y), 0.95, fc="white", ec=GREEN, lw=0.5, zorder=4))
    text(ax, x0 + 1.8, 75.6, "18", size=5, color=MUTED); text(ax, x0 + 1.8 + 15 * 2.42 + 0.8, 75.6, "28", size=5, color=MUTED)
    text(ax, x0 + 1.8, 63.8, "48", size=5, color=MUTED); text(ax, x0 + 1.8 + 15 * 2.42 + 0.8, 63.8, "38", size=5, color=MUTED)
    box(ax, x0, 22, x1 - x0, 37, ec=INK, lw=0.6)
    text(ax, (x0 + x1) / 2, 49, "Transformer decoder", size=7, weight="bold")
    text(ax, (x0 + x1) / 2, 41.5, "each slot query attends to the\nstructure tokens and the null token", size=5.6,
         color=MUTED, linespacing=1.15)
    text(ax, (x0 + x1) / 2, 30.5, "learned slot embeddings;\nno anatomical ordering imposed", size=5.6, color=MUTED,
         linespacing=1.15)
    arrow(ax, ((x0 + x1) / 2, 62.5), ((x0 + x1) / 2, 59.2))
    arrow(ax, entry, (x0, 38))
    return (x1, 52), (x1, 30)


def heads(ax, p_in, o_in):
    x0, x1 = 108, 140
    # pointer head
    box(ax, x0, 45, x1 - x0, 31, ec=GREEN, lw=0.8)
    text(ax, x0 + 2, 73.3, "Pointer head", size=7, weight="bold", color=GREEN, ha="left")
    text(ax, x0 + 2, 70.1, "which structure fills the slot?", size=5.5, color=MUTED, ha="left")
    rows, cols = 10, 8
    gx, gy, cw, ch = x0 + 7.5, 47.2, 2.7, 1.85
    grid = np.full((rows, cols), 0.06)
    assign = [1, 2, 0, 3, 4, 0, 5, 6, 7, 0]                      # 0 = null
    for r, c in enumerate(assign):
        grid[r, c] = 0.9
    for r in range(rows):
        for c in range(cols):
            fc = SKY if c == 0 else GREEN
            ax.add_patch(Rectangle((gx + c * cw, gy + (rows - 1 - r) * ch), cw * 0.92, ch * 0.88, fc=fc,
                                   alpha=float(grid[r, c]), ec="none", zorder=3))
    text(ax, gx + cw / 2, gy + rows * ch + 1.4, "null", size=5, color=SKY, weight="bold")
    text(ax, gx + 4.5 * cw, gy + rows * ch + 1.4, "structures", size=5, color=MUTED)
    text(ax, gx - 1.2, gy + rows * ch / 2, "slots", size=5, color=MUTED, ha="right", rotation=90)
    text(ax, x1 - 1.5, 46.6, "illustrative", size=4.8, color=GREY, ha="right", style="italic")
    # occupancy head
    box(ax, x0, 18, x1 - x0, 23, ec=BLUE, lw=0.8)
    text(ax, x0 + 2, 38.3, "Occupancy head", size=7, weight="bold", color=BLUE, ha="left")
    states = [("natural tooth", BLUE), ("implant", BLUE), ("pontic", BLUE), ("residual root", BLUE), ("absent", SKY)]
    for k, (lab, c) in enumerate(states):
        cx = x0 + 2 + (k % 2) * 15
        cy = 33.5 - (k // 2) * 4.6
        box(ax, cx, cy - 1.7, 14, 3.4, ec=c, fc="white", lw=0.5, r=1.0, z=3)
        text(ax, cx + 7, cy, lab, size=5.4, color=c, zorder=4, weight="bold" if lab == "absent" else "normal")
    arrow(ax, p_in, (x0, 58), rad=0.0)
    arrow(ax, o_in, (x0, 30), rad=0.0)
    return (x1, 60), (x1, 30)


def output(ax, p_out, o_out):
    x0, x1 = 145, 178
    box(ax, x0, 55, x1 - x0, 21, ec=INK, lw=0.6)
    text(ax, (x0 + x1) / 2, 69.6, "Chart decoding", size=7, weight="bold")
    text(ax, (x0 + x1) / 2, 64.6, "gap-aware alignment (below);", size=5.6, color=MUTED)
    text(ax, (x0 + x1) / 2, 61.6, "comparators: Hungarian matching", size=5.6, color=MUTED)
    text(ax, (x0 + x1) / 2, 58.6, "on pointer (+ appearance) costs", size=5.6, color=MUTED)
    arrow(ax, p_out, (x0, 65))
    arrow(ax, o_out, (x0, 58))
    arrow(ax, ((x0 + x1) / 2, 55), ((x0 + x1) / 2, 50.8))
    # chart
    text(ax, (x0 + x1) / 2, 48.6, "Predicted chart", size=7, weight="bold")
    cw, ch, gx = 1.95, 3.2, x0 + 0.8
    for row, fdis, gy in ((0, UPPER, 40.2), (1, LOWER, 36.4)):
        for k, fdi in enumerate(fdis):
            x = gx + k * cw + (0.5 if k >= 8 else 0)
            fc = SKY if fdi in (18, 28, 38, 48, 36) else "white"
            ax.add_patch(Rectangle((x, gy), cw * 0.88, ch * 0.9, fc=fc, ec=GREY, lw=0.35, zorder=3))
            if fdi == 46:
                implant_glyph(ax, x + cw * 0.44, gy + ch * 0.45, ch * 0.75)
    text(ax, gx, 45.0, "18", size=5, color=MUTED, ha="left"); text(ax, gx + 16 * cw + 0.5, 45.0, "28", size=5, color=MUTED, ha="right")
    text(ax, gx, 34.2, "48", size=5, color=MUTED, ha="left"); text(ax, gx + 16 * cw + 0.5, 34.2, "38", size=5, color=MUTED, ha="right")
    ax.add_patch(Rectangle((x0 + 1, 28.6), 2.2, 2.2, fc=SKY, ec=GREY, lw=0.35, zorder=3))
    text(ax, x0 + 4.4, 29.7, "absent (e.g. 36)", size=5.5, ha="left")
    implant_glyph(ax, x0 + 21.5, 29.7, 2.4)
    text(ax, x0 + 23.6, 29.7, "implant (46)", size=5.5, ha="left")
    box(ax, x0, 12, x1 - x0, 12.5, ec=GREY, lw=0.6, ls=(0, (2, 1.5)))
    text(ax, (x0 + x1) / 2, 20.4, "The alignment enforces order;", size=5.6)
    text(ax, (x0 + x1) / 2, 17.4, "for Hungarian decoding, order", size=5.6)
    text(ax, (x0 + x1) / 2, 14.4, "inversions are counted as errors", size=5.6)


def fusion(ax):
    """Gap-aware alignment: per-position evidence -> ordered alignment with gap costs (exact DP)."""
    x0, x1 = 39, 140
    box(ax, x0, -6, x1 - x0, 20, ec=GREEN, fc=PANEL, lw=0.8)
    text(ax, x0 + 2, 10.6, "Gap-aware alignment (per jaw)", size=7, weight="bold", ha="left", color="#00785A")
    text(ax, x0 + 2, 6.9, "teeth sorted left to right are aligned in order to the 16 positions; skipped positions are absent",
         size=5.6, ha="left")
    text(ax, x0 + 2, 3.4, r"evidence per match: $w_\pi \log \pi_p(i) + w_F \log p_{\mathrm{FDI}}(p \mid i) + w_o \log p_p(\mathrm{present})$;"
         r"  per skip: $w_a \log p_p(\mathrm{absent})$", size=5.6, ha="left")
    text(ax, x0 + 2, -0.2, r"gap term: $-w_g\,(\mathrm{space}/\bar{w} - \sum_{\mathrm{skipped}} c_{\mathrm{type}})^2$ between neighbouring teeth",
         size=5.8, ha="left")
    text(ax, x0 + 2, -3.6, "11 weights learned as a CRF; exact DP gives the best chart and P(tooth i at position p)",
         size=5.6, color=MUTED, ha="left")
    # features feed the classifier; the alignment feeds the chart
    ax.plot([18.5, 18.5, x0], [26.0, 4.0, 4.0], color=GREY, lw=0.6, zorder=2)
    arrow(ax, (x0 - 0.2, 4.0), (x0 + 0.2, 4.0), color=GREY)
    ax.plot([x1, 142.6, 142.6], [4.0, 4.0, 56.6], color=INK, lw=0.75, zorder=4)
    arrow(ax, (142.6, 56.6), (145.0, 56.6))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("manuscript/figures/fig3_slot_model"))
    args = parser.parse_args()
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W); ax.set_ylim(-8, -8 + H); ax.set_aspect("equal"); ax.axis("off")
    e_in = structures(ax)
    d_in = encoder(ax, e_in)
    p_in, o_in = decoder(ax, d_in)
    p_out, o_out = heads(ax, p_in, o_in)
    output(ax, p_out, o_out)
    fusion(ax)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {"dpi": 600}), (".svg", {"dpi": 600}), (".png", {"dpi": 600})):
        fig.savefig(args.out.with_suffix(ext), **kw)
    print(f"font={FONT}; wrote {args.out}.pdf/.svg/.png")


if __name__ == "__main__":
    main()
