"""Figure 2 (FDI-charting paper v3): framework overview with contributions C1-C3.

Drawn in code (no generative AI). Coordinates are millimetres at final print size (180 x 92 mm).
Columns 2 and 4 show a real internal-test radiograph (HITL Teeth Segmentation, image 3341, the same as Fig. 8a):
its tooth boxes, and in column 4 the alignment's per-position decision at the 2% target (lambda = 0.906), read
from outputs/runbooks/gap_alignment/fig2_example_status.json (alignment C composite scores).

    python scripts/figures/fig2_framework.py --out manuscript/figures/fig2_framework
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

MM = 1 / 25.4
W, H = 180, 92
BLUE, ORANGE, GREY, VERM, SKY, GREEN, PURPLE = "#0072B2", "#E69F00", "#999999", "#D55E00", "#56B4E9", "#009E73", "#CC79A7"
INK, MUTED, PANEL = "#222222", "#555555", "#F5F7FA"
ORANGE_T, GREEN_T, SKY_T = "#8A5F00", "#00785A", "#1D6FA5"
for family in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"):
    if any(family == f.name for f in font_manager.fontManager.ttflist):
        FONT = family
        break
plt.rcParams.update({"font.family": FONT, "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none", "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold"})

EXAMPLE_IMAGE = Path("datasets/derived/unified_coco/v0.1.0/images/hitl_teeth_segmentation_482_3e80a7e2e9.jpg")
EXAMPLE_BOXES = Path("outputs/runbooks/gap_alignment/fig8_examples.json")
EXAMPLE_STATUS = Path("outputs/runbooks/gap_alignment/fig2_example_status.json")


def load_example():
    import json
    d = next(x for x in json.loads(EXAMPLE_BOXES.read_text(encoding="utf-8")) if x["image_id"] == 3341)
    st = json.loads(EXAMPLE_STATUS.read_text(encoding="utf-8"))
    return [(t["bbox"], t["reference"]) for t in d["teeth"]], {s["fdi"]: s for s in st["slots"]}, st["lambda"]


def radiograph(ax, xl, xr, ytop, teeth, colour_of, lw=0.45, pad=25):
    """Draw the cropped radiograph between xl and xr (mm), top edge at ytop; returns the bottom edge."""
    from PIL import Image, ImageOps
    xs = [b[0] for b, _ in teeth] + [b[0] + b[2] for b, _ in teeth]
    ys = [b[1] for b, _ in teeth] + [b[1] + b[3] for b, _ in teeth]
    with Image.open(EXAMPLE_IMAGE) as im:
        im = ImageOps.grayscale(im)
        c = (max(0, min(xs) - pad), max(0, min(ys) - pad), min(im.width, max(xs) + pad), min(im.height, max(ys) + pad))
        crop = im.crop(tuple(int(v) for v in c))
    k = (xr - xl) / (c[2] - c[0])
    yb = ytop - (c[3] - c[1]) * k
    ax.imshow(crop, cmap="gray", extent=(xl, xr, yb, ytop), zorder=2, interpolation="bilinear")
    ax.add_patch(Rectangle((xl, yb), xr - xl, ytop - yb, fill=False, ec=GREY, lw=0.4, zorder=4))
    for (x, y, w, h), fdi in teeth:
        ax.add_patch(Rectangle((xl + (x - c[0]) * k, ytop - (y - c[1] + h) * k), w * k, h * k, fill=False,
                               ec=colour_of(fdi), lw=lw, zorder=3))
    return yb


UPPER = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]


def box(ax, x, y, w, h, ec=INK, fc="white", lw=0.6, r=1.5, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def text(ax, x, y, s, size=7, weight="normal", color=INK, ha="left", va="center", **kw):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, **kw)


def arrow(ax, p, q, color=INK, lw=0.75, rad=0.0, z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=1.6,head_width=0.9", mutation_scale=1,
                                 lw=lw, color=color, connectionstyle=f"arc3,rad={rad}", zorder=z,
                                 shrinkA=0, shrinkB=0))


def badge(ax, x, y, label, color):
    ax.add_patch(Circle((x, y), 3.0, fc=color, ec="white", lw=0.8, zorder=6))
    text(ax, x, y, label, size=7, weight="bold", color="white", ha="center", zorder=7)


def chip(ax, x, y, label, color, w=7.0):
    box(ax, x, y - 1.8, w, 3.6, ec=color, fc="white", lw=0.6, r=1.0, z=3)
    text(ax, x + w / 2, y, label, size=6, weight="bold", color=color, ha="center", zorder=4)


def column_header(ax, x0, x1, label):
    text(ax, (x0 + x1) / 2, H - 4, label, size=7.5, weight="bold", ha="center")
    ax.plot([x0 + 1, x1 - 1], [H - 7, H - 7], color=GREY, lw=0.4)


# ---------------------------------------------------------------- column 1: data
def column_data(ax):
    x0, x1 = 2, 40
    column_header(ax, x0, x1, "1  Data")
    sources = [("AKU Dental", "FDI numbering: E"), ("DENTEX numbering", "FDI numbering: E"),
               ("DENTEX diagnosis", "only diseased teeth numbered: P"),
               ("Dual-labelled", "FDI numbering: E"), ("HITL", "FDI numbering: E")]
    y = 77
    for name, note in sources:
        ec = ORANGE if "P" == note[-1] else GREY
        box(ax, x0, y - 3, x1 - x0, 6, ec=ec, fc="white", lw=0.5, r=1.2)
        text(ax, x0 + 1.8, y + 0.9, name, size=6.5, weight="bold")
        text(ax, x0 + 1.8, y - 1.4, note, size=5.5, color=MUTED)
        y -= 7.6
    arrow(ax, ((x0 + x1) / 2, y + 4.2), ((x0 + x1) / 2, y + 0.6))
    top = y + 0.6
    box(ax, x0, 6, x1 - x0, top - 6, ec=BLUE, fc=PANEL, lw=0.9)
    badge(ax, x0 + 4.2, top - 3.6, "C1", BLUE)
    text(ax, x0 + 8.8, top - 2.4, "Numbering-aware", size=7, weight="bold", color=BLUE)
    text(ax, x0 + 8.8, top - 5.2, "slot targets", size=7, weight="bold", color=BLUE)
    chip(ax, x0 + 2.0, top - 10.2, "E", BLUE, 6.5)
    text(ax, x0 + 10.0, top - 10.2, "every tooth numbered", size=5.5)
    chip(ax, x0 + 2.0, top - 14.8, "P", ORANGE_T, 6.5)
    text(ax, x0 + 10.0, top - 14.8, "some teeth numbered", size=5.5)
    text(ax, x0 + 2, top - 19.4, "absence targets only from E", size=5.5, color=INK)
    text(ax, x0 + 2, top - 21.8, "images with every tooth numbered", size=5.5, color=INK)
    text(ax, x0 + 2, 9.0, "leakage-group deduplication", size=5.5, color=MUTED)
    return (x1, (6 + top) / 2)


# ------------------------------------------------------------ column 2: perception
def column_perception(ax, entry):
    x0, x1 = 46, 82
    column_header(ax, x0, x1, "2  Perception")
    # detector, shown on a real radiograph
    teeth, _, _ = load_example()
    box(ax, x0, 55, x1 - x0, 25, ec=INK, lw=0.6)
    text(ax, x0 + 2, 77.6, "Structure detector", size=7, weight="bold")
    text(ax, x0 + 2, 74.7, "Mask R-CNN (ResNet-50 FPN)", size=5.8, color=MUTED)
    radiograph(ax, x0 + 1.2, x1 - 1.2, 72.3, teeth, lambda f: "white", lw=0.4)
    arrow(ax, entry, (x0, 67), rad=-0.15)
    arrow(ax, ((x0 + x1) / 2, 55), ((x0 + x1) / 2, 51.4))
    # encoder
    box(ax, x0, 36.6, x1 - x0, 14.8, ec=INK, lw=0.6)
    text(ax, x0 + 2, 48.4, "Frozen encoder", size=7, weight="bold")
    text(ax, x0 + 2, 45.5, "DINOv2 ViT-S/14 crop features", size=5.8, color=MUTED)
    text(ax, x0 + 2, 42.8, "+ normalised box geometry", size=5.8, color=MUTED)
    text(ax, x0 + 2, 40.1, "cached once per image", size=5.8, color=MUTED)
    arrow(ax, ((x0 + x1) / 2, 36.6), ((x0 + x1) / 2, 32.6))
    # tokens
    box(ax, x0, 20.0, x1 - x0, 12.6, ec=GREY, fc=PANEL, lw=0.5)
    text(ax, x0 + 2, 29.2, "Structure tokens", size=7, weight="bold")
    for k in range(8):
        ax.add_patch(Rectangle((x0 + 3 + k * 3.9, 22.2), 3.0, 3.0, fc=BLUE, ec="none", alpha=0.25 + 0.08 * k, zorder=3))
    text(ax, x0 + 2, 15.2, "Results use reference boxes and,", size=5.5, color=MUTED)
    text(ax, x0 + 2, 12.5, "end to end, the detector's boxes", size=5.5, color=MUTED)
    text(ax, x0 + 2, 9.8, "(trained on fully boxed images)", size=5.5, color=MUTED)
    return (x1, 26.3)


# ----------------------------------------------------------------- column 3: models
def column_models(ax, tokens):
    x0, x1 = 88, 134
    column_header(ax, x0, x1, "3  Chart")
    box(ax, x0, 6, x1 - x0, 75, ec=GREEN, lw=0.9)
    text(ax, x0 + 2.5, 77.4, "Per-position evidence", size=7, weight="bold", color=GREEN_T)
    text(ax, x0 + 2.5, 73.6, "slot-query model: each FDI slot points to", size=5.6)
    text(ax, x0 + 2.5, 71.1, "one structure or to a null token (= absent)", size=5.6)
    qy, ty = 64.4, 56.4
    xs = [x0 + 13 + k * 4.4 for k in range(7)]
    NULL = 4                                    # this slot has no tooth -> null token
    for k, x in enumerate(xs):
        ax.add_patch(Circle((x, qy), 1.3, fc="white", ec=SKY if k == NULL else GREEN, lw=0.6, zorder=4))
        fc, alpha = (SKY, 1.0) if k == NULL else (BLUE, 0.45)
        ax.add_patch(Rectangle((x - 1.2, ty - 1.2), 2.4, 2.4, fc=fc, ec="none", alpha=alpha, zorder=4))
        ax.plot([x, x], [qy - 1.3, ty + 1.2], color=SKY if k == NULL else GREEN, lw=0.6,
                ls=(0, (1.5, 1)) if k == NULL else "-", zorder=3)
    text(ax, x0 + 2.5, qy, "slots", size=5.2, color=MUTED)
    text(ax, x0 + 2.5, ty, "tokens", size=5.2, color=MUTED)
    text(ax, x0 + 2.5, 50.6, r"FDI classifier: $p_{\mathrm{FDI}}(j \mid i)$ from tooth shape", size=5.6)
    # gap-aware alignment (the contribution)
    box(ax, x0 + 2.0, 8.5, x1 - x0 - 4.0, 37.5, ec=GREEN, fc=PANEL, lw=0.8, r=1.2, z=2)
    badge(ax, x0 + 6.0, 42.2, "C2", GREEN)
    text(ax, x0 + 10.4, 42.4, "Gap-aware alignment", size=6.8, weight="bold", color=GREEN_T, zorder=3)
    # mini schematic: positions, teeth in order, one skipped position and its gap
    px = [x0 + 6.5 + k * 4.7 for k in range(8)]
    for k, x in enumerate(px):
        ax.add_patch(Rectangle((x - 1.6, 33.6), 3.2, 2.6, fc=SKY if k == 3 else "white", ec=GREY, lw=0.35, zorder=4))
    teeth = [0, 1, 2, 4, 5, 6, 7]
    for k in teeth:
        tx = px[k] + (0.9 if k < 3 else -0.9)  # neighbours drift into the gap
        ax.add_patch(Rectangle((tx - 1.5, 25.2), 3.0, 5.0, fc="white", ec=BLUE, lw=0.5, zorder=4))
        ax.plot([px[k], tx], [33.6, 30.2], color=GREEN, lw=0.5, zorder=3)
    gl, gr = px[2] + 0.9 + 1.5, px[4] - 0.9 - 1.5
    ax.annotate("", xy=(gl, 23.6), xytext=(gr, 23.6), arrowprops=dict(arrowstyle="<->", lw=0.5, color=INK))
    text(ax, (gl + gr) / 2, 21.6, "space", size=5.0, ha="center", color=INK)
    text(ax, px[3], 37.6, "absent", size=5.0, ha="center", color=SKY_T, weight="bold")
    text(ax, x0 + 4.0, 18.0, "teeth stay in left-to-right order;", size=5.6, zorder=3)
    text(ax, x0 + 4.0, 15.6, "space between neighbours ≈ width", size=5.6, zorder=3)
    text(ax, x0 + 4.0, 13.2, "of the skipped (missing) teeth", size=5.6, zorder=3)
    text(ax, x0 + 4.0, 10.4, "exact DP: best chart + P(position)", size=5.6, color=MUTED, zorder=3)
    arrow(ax, tokens, (x0, 62), rad=-0.15)
    return (x1, 27), (x1, 27)


# ------------------------------------------------------- column 4: output and risk
def column_output(ax, c1_out, c2_out):
    x0, x1 = 140, 178
    column_header(ax, x0, x1, "4  Output and risk control")
    box(ax, x0, 6, x1 - x0, 75, ec=VERM, lw=0.9)
    badge(ax, x0 + 4.2, 77.2, "C3", VERM)
    text(ax, x0 + 9, 77.4, "Chart-level", size=7, weight="bold", color=VERM)
    text(ax, x0 + 9, 74.4, "risk control", size=7, weight="bold", color=VERM)
    # the same radiograph: the alignment's decision per position at the 2% target (real model output)
    teeth, status, lam = load_example()
    auto = lambda f: status[f]["auto"]
    yb = radiograph(ax, x0 + 2.0, x1 - 2.0, 70.6, teeth, lambda f: GREEN if auto(f) else VERM, lw=0.5)
    cw, ch, gx = 1.85, 2.9, x0 + 4.3
    for row, fdis, gy in ((0, UPPER, yb - 5.2), (1, LOWER, yb - 8.5)):
        for k, fdi in enumerate(fdis):
            cx = gx + k * cw + (0.6 if k >= 8 else 0)
            ax.add_patch(Rectangle((cx, gy), cw * 0.86, ch, fc=GREEN if auto(fdi) else VERM, ec="white", lw=0.3, zorder=3))
            if status[fdi]["absent"]:
                text(ax, cx + cw * 0.43, gy + ch / 2, "–", size=5.6, weight="bold", color="white", ha="center", zorder=4)
        text(ax, gx - 0.5, gy + ch / 2, str(fdis[0]), size=4.8, color=MUTED, ha="right")
        text(ax, gx + 16 * cw + 0.8, gy + ch / 2, str(fdis[-1]), size=4.8, color=MUTED)
    ly = yb - 12.6
    for lx, c, lab in ((gx - 1.6, GREEN, "auto-filled"), (gx + 12.4, VERM, "review")):
        ax.add_patch(Rectangle((lx, ly - 1.0), 2.0, 2.0, fc=c, ec="none", zorder=3))
        text(ax, lx + 2.8, ly, lab, size=5.4)
    text(ax, gx + 23.6, ly, "– absent", size=5.4, weight="bold")
    text(ax, gx - 1.6, ly - 4.6, r"Confidence $\geq \hat{\lambda}$: filled automatically", size=5.6)
    text(ax, gx - 1.6, ly - 7.0, rf"(here $\hat{{\lambda}}$ = {lam:.3f}, the 2% target)", size=5.6, color=MUTED)
    box(ax, gx - 2.0, 20.6, 33.6, 8.6, ec=VERM, fc="#FFF4EE", lw=0.5, r=1.0, z=2)
    text(ax, gx + 14.8, 26.6, r"E[wrong filled / assessable] $\leq \alpha$", size=6.2, weight="bold", ha="center", color=VERM, zorder=4)
    text(ax, gx + 14.8, 23.0, r"$\hat{\lambda}$ fitted once on calibration data", size=5.4, ha="center", color=INK, zorder=4)
    gx = gx - 1.6
    text(ax, gx, 16.4, "Per-source thresholds;", size=5.6, color=MUTED)
    text(ax, gx, 13.9, "unseen source → review all", size=5.6, color=MUTED)
    text(ax, gx, 10.4, "Dentist confirms flagged", size=5.6, color=MUTED)
    text(ax, gx, 7.9, "slots before export", size=5.6, color=MUTED)
    arrow(ax, c1_out, (x0, 40), rad=0.15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("manuscript/figures/fig2_framework"))
    args = parser.parse_args()
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
    release = column_data(ax)
    tokens = column_perception(ax, release)
    c1, c2 = column_models(ax, tokens)
    column_output(ax, c1, c2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {"dpi": 600}), (".svg", {"dpi": 600}), (".png", {"dpi": 600})):
        fig.savefig(args.out.with_suffix(ext), **kw)
    print(f"font={FONT}; wrote {args.out}.pdf/.svg/.png")


if __name__ == "__main__":
    main()
