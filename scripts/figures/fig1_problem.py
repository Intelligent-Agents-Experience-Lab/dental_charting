"""Figure 1: why a dental chart needs an explicit "absent" output.

FDI-charting paper (v3). Vector figure drawn in code (no generative AI). Every panel is a
schematic of a lower-right quadrant in which tooth 46 has been extracted; no radiograph is
shown, so no image licence is needed. Coordinates are millimetres at print size (180 x 84 mm).

    python scripts/figures/fig1_problem.py --out manuscript/figures/fig1_problem
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MPath

MM = 1 / 25.4
W, H = 180, 84
BLUE, ORANGE, GREY, VERM, SKY, GREEN = "#0072B2", "#E69F00", "#999999", "#D55E00", "#56B4E9", "#009E73"
INK, MUTED, PANEL = "#222222", "#555555", "#F2F2F2"
# darker text inks for the light hues (text never wears a low-contrast fill colour)
ORANGE_T, GREEN_T, SKY_T = "#8A5F00", "#00785A", "#1D6FA5"
for family in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"):
    if any(family == f.name for f in font_manager.fontManager.ttflist):
        FONT = family
        break
plt.rcParams.update({"font.family": FONT, "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})

QUAD = [48, 47, 46, 45, 44, 43, 42, 41]          # image left = patient right
MISSING = 46
PRESENT = [f for f in QUAD if f != MISSING]

MOLAR = [(-0.50, 0.06), (-0.40, 0.0), (0.40, 0.0), (0.50, 0.06), (0.48, 0.36), (0.34, 0.46),
         (0.38, 0.93), (0.27, 1.0), (0.15, 0.64), (0.0, 0.56), (-0.15, 0.64), (-0.27, 1.0),
         (-0.38, 0.93), (-0.34, 0.46), (-0.48, 0.36)]
SINGLE = [(-0.44, 0.06), (-0.34, 0.0), (0.34, 0.0), (0.44, 0.06), (0.43, 0.36), (0.28, 0.47),
          (0.11, 0.97), (0.0, 1.0), (-0.11, 0.97), (-0.28, 0.47), (-0.43, 0.36)]


def text(ax, x, y, s, size=7, weight="normal", color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, **kw)


def box(ax, x, y, w, h, ec=GREY, fc="white", lw=0.5, r=2.0, z=1, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z, ls=ls))


def lower_tooth(ax, cx, top, w, h, fdi, edge="#555555", lw=0.5, z=3):
    """Lower tooth: crown at `top`, roots pointing down."""
    glyph = MOLAR if fdi % 10 >= 6 else SINGLE
    verts = [(cx + u * w, top - v * h) for u, v in glyph]
    verts.append(verts[0])
    codes = [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 2) + [MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), fc="white", ec=edge, lw=lw, zorder=z))


def slot_x(x0, k, pitch):
    return x0 + k * pitch


def quadrant(ax, x0, pitch, top, h=11.0):
    """Draw the seven present teeth at their true positions; return x of every position."""
    xs = {fdi: slot_x(x0, k, pitch) for k, fdi in enumerate(QUAD)}
    for fdi in PRESENT:
        lower_tooth(ax, xs[fdi], top, pitch * 0.78, h, fdi)
    return xs


def chart_strip(ax, xs, y, states, pitch, label=None):
    """states[fdi] = (text, fill, edge, text colour)."""
    for fdi in QUAD:
        t, fc, ec, tc = states[fdi]
        ax.add_patch(Rectangle((xs[fdi] - pitch * 0.45, y), pitch * 0.9, 4.0, fc=fc, ec=ec,
                               lw=1.1 if ec == VERM else 0.4, zorder=4))
        text(ax, xs[fdi], y + 2.0, t, size=5.8, color=tc, weight="bold" if ec == VERM else "normal", zorder=5)
    if label:
        text(ax, xs[QUAD[0]] - pitch * 0.55, y + 2.0, label, size=5.4, color=MUTED, ha="right")


OK = lambda f: (str(f), "white", GREY, INK)
ABSENT_OK = ("–", SKY, GREY, INK)


def panel(ax, x0, title, subtitle):
    box(ax, x0, 33, 57, 45, ec=GREY, fc="white", lw=0.5)
    text(ax, x0 + 28.5, 74.2, title, size=7, weight="bold")
    text(ax, x0 + 28.5, 70.6, subtitle, size=5.7, color=MUTED)


def panel_a(ax, x0):
    panel(ax, x0, "Lower right quadrant", "tooth 46 extracted")
    pitch = 6.4
    xs = quadrant(ax, x0 + 6.0, pitch, 63.0)
    for fdi in PRESENT:
        text(ax, xs[fdi], 49.6, str(fdi), size=6.2, weight="bold")
    text(ax, xs[MISSING], 57.0, "gap", size=5.6, color=MUTED, style="italic")
    chart_strip(ax, xs, 38.5, {f: (ABSENT_OK if f == MISSING else OK(f)) for f in QUAD}, pitch)
    text(ax, x0 + 28.5, 35.6, "correct chart", size=5.6, color=MUTED)
    return xs


def panel_b(ax, x0):
    panel(ax, x0, "Numbering the detected teeth", "count from the midline, no absent state")
    pitch = 6.4
    xs = quadrant(ax, x0 + 6.0, pitch, 63.0)
    # sequential labels from the midline: 41..45 correct, then 47 -> "46", 48 -> "47"
    given = {41: 41, 42: 42, 43: 43, 44: 44, 45: 45, 47: 46, 48: 47}
    for fdi in PRESENT:
        wrong = given[fdi] != fdi
        text(ax, xs[fdi], 49.6, str(given[fdi]), size=6.2, weight="bold", color=VERM if wrong else INK)
    ax.annotate("", xy=(xs[48] - 1.5, 46.2), xytext=(xs[45] + 0.5, 46.2),
                arrowprops=dict(arrowstyle="-|>", color=VERM, lw=0.7, mutation_scale=5))
    text(ax, (xs[48] + xs[45]) / 2, 44.3, "shift", size=5.4, color=VERM)
    states = {f: OK(f) for f in QUAD}
    states[48] = ("–", SKY, VERM, INK)          # says 48 is missing
    states[47] = ("47", "white", VERM, VERM)    # charted present, but the tooth in it is 48
    states[46] = ("46", "white", VERM, VERM)    # charted present, although 46 is absent
    chart_strip(ax, xs, 38.5, states, pitch)
    text(ax, x0 + 28.5, 35.6, "every tooth detected, 3 of 8 positions wrong", size=5.6, color=VERM)


def panel_c(ax, x0):
    panel(ax, x0, "Absence-aware chart (this work)", "each position takes a tooth or stays empty")
    pitch = 6.4
    xs = quadrant(ax, x0 + 6.0, pitch, 59.5, h=9.5)
    qy = 65.6
    for fdi in QUAD:
        null = fdi == MISSING
        ax.add_patch(Circle((xs[fdi], qy), 1.25, fc="white", ec=SKY if null else GREEN, lw=0.6, zorder=5))
        if null:
            ax.plot([xs[fdi], xs[fdi]], [qy - 1.25, 55.6], color=SKY, lw=0.7, ls=(0, (1.5, 1)), zorder=4)
            ax.add_patch(Rectangle((xs[fdi] - 1.3, 52.6), 2.6, 2.6, fc=SKY, ec="none", zorder=5))
            text(ax, xs[fdi], 49.6, "null", size=5.6, color=SKY_T, weight="bold")
        else:
            ax.plot([xs[fdi], xs[fdi]], [qy - 1.25, 59.7], color=GREEN, lw=0.6, zorder=4)
            text(ax, xs[fdi], 47.3, str(fdi), size=6.2, weight="bold")
    text(ax, xs[QUAD[0]] - 2.0, qy + 3.2, "slots", size=5.2, color=MUTED, ha="left")
    chart_strip(ax, xs, 38.5, {f: (ABSENT_OK if f == MISSING else OK(f)) for f in QUAD}, pitch)
    text(ax, x0 + 28.5, 35.6, "absence is predicted, 0 of 8 wrong", size=5.6, color=GREEN_T)


def panel_d(ax):
    box(ax, 2, 2, 176, 27, ec=GREY, fc=PANEL, lw=0.5)
    text(ax, 4.5, 25.4, "When does an unnumbered position mean “absent”?", size=7, weight="bold", ha="left")
    pitch = 5.6
    cases = [
        (6.0, "Fully numbered source (state E)", "every present tooth is numbered",
         {f: str(f) for f in PRESENT}, {f: (ABSENT_OK if f == MISSING else OK(f)) for f in QUAD},
         "unnumbered position: absence target", BLUE),
        (92.0, "Partly numbered source (state P)", "DENTEX diagnosis subset: only diseased teeth numbered (median 5 per image)",
         {47: "47", 44: "44"}, {f: (OK(f) if f in (47, 44) else ("?", "white", GREY, GREY)) for f in QUAD},
         "unnumbered position: no target", ORANGE_T),
    ]
    for x0, title, sub, numbers, states, verdict, color in cases:
        text(ax, x0, 21.2, title, size=6.4, weight="bold", color=color, ha="left")
        text(ax, x0, 18.0, sub, size=5.4, color=MUTED, ha="left")
        xs = {fdi: x0 + 3.0 + k * pitch for k, fdi in enumerate(QUAD)}
        for fdi in PRESENT:
            lower_tooth(ax, xs[fdi], 15.6, pitch * 0.74, 7.0, fdi, lw=0.4)
            text(ax, xs[fdi], 7.3, numbers.get(fdi, "–"), size=5.6,
                 color=color if fdi in numbers else GREY, weight="bold" if fdi in numbers else "normal")
        tx = x0 + 3.0 + 8 * pitch + 1.0
        text(ax, tx, 13.0, "slot targets", size=5.2, color=MUTED, ha="left")
        sx = {fdi: tx + 1.8 + k * 3.9 for k, fdi in enumerate(QUAD)}
        for fdi in QUAD:
            t, fc, ec, tc = states[fdi]
            ax.add_patch(Rectangle((sx[fdi] - 1.8, 8.2), 3.6, 3.4, fc=fc, ec=ec, lw=0.4, zorder=4))
            text(ax, sx[fdi], 9.9, t, size=4.8, color=tc, zorder=5)
        text(ax, tx, 5.2, verdict, size=5.4, color=color, ha="left", weight="bold")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("manuscript/figures/fig1_problem"))
    args = parser.parse_args()
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
    panel_a(ax, 2.0)
    panel_b(ax, 61.5)
    panel_c(ax, 121.0)
    panel_d(ax)
    for x, y, letter in ((2.0, 82.5, "a"), (61.5, 82.5, "b"), (121.0, 82.5, "c"), (0.2, 31.6, "d")):
        text(ax, x, y, letter, size=9, weight="bold", ha="left", va="top")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 600})):
        fig.savefig(args.out.with_suffix(ext), **kw)
    print(f"font={FONT}; wrote {args.out}.pdf/.svg/.png")


if __name__ == "__main__":
    main()
