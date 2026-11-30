"""Figure 5 (FDI-charting paper v3): risk-controlled automatic filling (C3).

Vector figure drawn in code (no generative AI). Every number in this figure is an
illustration of the procedure (fixed seed), not a result; the real curve is Figure 10.
Double column, 180 x 62 mm.

    python scripts/figures/fig5_risk_control.py --out manuscript/figures/fig5_risk_control
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Rectangle

MM = 1 / 25.4
W, H = 180, 62
GREEN, VERM, PURPLE, GREY, BLUE = "#009E73", "#D55E00", "#CC79A7", "#999999", "#0072B2"
INK, MUTED = "#222222", "#555555"
for family in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"):
    if any(family == f.name for f in font_manager.fontManager.ttflist):
        FONT = family
        break
plt.rcParams.update({"font.family": FONT, "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic",
                     "mathtext.bf": FONT + ":bold", "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5})

UPPER = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]
LAMBDA = 0.90                     # illustrative frozen threshold
WRONG_FILLED = 26                 # illustrative: auto-filled but wrong


def text(ax, x, y, s, size=7, weight="normal", color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, **kw)


def illustrative_scores():
    rng = np.random.default_rng(20261030)
    scores = {}
    for fdi in UPPER + LOWER:
        hard = fdi % 10 == 8 or fdi in (36, 46, 25)          # third molars and a few others are harder
        scores[fdi] = float(np.round(rng.uniform(0.55, 0.88) if hard else rng.uniform(0.91, 0.995), 2))
    scores[WRONG_FILLED] = 0.93
    return scores


def panel_a(ax):
    text(ax, 2, 59, "a", size=9, weight="bold", ha="left")
    text(ax, 42, 59, "One chart at the frozen threshold", size=7, weight="bold")
    scores = illustrative_scores()
    cw, ch, gx = 4.75, 5.2, 3.0
    for fdis, gy, label_y in ((UPPER, 41.0, 48.4), (LOWER, 34.6, 32.6)):
        for k, fdi in enumerate(fdis):
            x = gx + k * cw + (0.6 if k >= 8 else 0)
            s = scores[fdi]
            auto = s >= LAMBDA
            ax.add_patch(FancyBboxPatch((x, gy), cw * 0.9, ch * 0.9, boxstyle="round,pad=0,rounding_size=0.6",
                                        fc=GREEN if auto else VERM, ec="none", alpha=0.9 if auto else 0.85, zorder=2))
            if fdi == WRONG_FILLED:
                ax.add_patch(FancyBboxPatch((x - 0.45, gy - 0.45), cw * 0.9 + 0.9, ch * 0.9 + 0.9,
                                            boxstyle="round,pad=0,rounding_size=0.9", fc="none", ec=PURPLE,
                                            lw=1.4, zorder=3))
            text(ax, x + cw * 0.45, gy + ch * 0.45, f"{s:.2f}"[1:], size=4.8, color="white", weight="bold", zorder=4)
            text(ax, x + cw * 0.45, label_y, str(fdi), size=4.6, color=MUTED)
    # callout for the wrong but filled slot
    k = UPPER.index(WRONG_FILLED)
    x = gx + k * cw + 0.6 + cw * 0.45
    ax.annotate("", xy=(x, 50.0), xytext=(x + 4, 53.8),
                arrowprops=dict(arrowstyle="-", color=PURPLE, lw=0.6))
    text(ax, x + 4.6, 54.4, "wrong but auto-filled:\ncounted in the risk", size=5.4, color=PURPLE, ha="left",
         linespacing=1.05)
    # legend
    for k2, (fc, lab) in enumerate(((GREEN, rf"auto-filled ($s \geq \hat{{\lambda}}$ = {LAMBDA:.2f})"),
                                    (VERM, "sent to review"))):
        lx = 4 + k2 * 40
        ax.add_patch(FancyBboxPatch((lx, 24.0), 3.2, 3.2, boxstyle="round,pad=0,rounding_size=0.5", fc=fc,
                                    ec="none", zorder=2))
        text(ax, lx + 4.4, 25.6, lab, size=5.8, ha="left")
    text(ax, 3, 19.0, "Cell value = slot confidence s (decimal point omitted: .97 = 0.97).", size=5.4,
         color=MUTED, ha="left")
    text(ax, 3, 15.4, "Risk = wrongly filled slots / assessable slots, per image.", size=5.4, color=MUTED, ha="left")
    text(ax, 3, 6.0, "illustrative values", size=4.8, color=GREY, ha="left", style="italic")


def panel_b(fig, ax):
    x0 = 87
    text(ax, x0, 59, "b", size=9, weight="bold", ha="left")
    text(ax, x0 + 23, 59, "Fitting the threshold", size=7, weight="bold")
    sub = fig.add_axes(((x0 + 6.5) / W, 18.0 / H, 38 / W, 33.5 / H))
    lam = np.linspace(0.5, 1.0, 200)
    risk = 0.16 * ((1.0 - lam) / 0.5) ** 0.8                      # illustrative, non-increasing
    n, alpha = 200, 0.05
    bound = n / (n + 1) * risk + 1 / (n + 1)
    lam_hat = float(lam[np.argmax(bound <= alpha)])
    assert abs(lam_hat - LAMBDA) < 0.01, lam_hat          # panels a and b use the same threshold
    sub.plot(lam, risk, color=BLUE, lw=1.1)
    sub.plot(lam, bound, color=BLUE, lw=0.8, ls=(0, (3, 2)))
    sub.axhline(alpha, color=INK, lw=0.6, ls=(0, (1.5, 1.5)))
    sub.axvline(lam_hat, color=VERM, lw=0.7, ls=(0, (3, 2)))
    sub.axvspan(lam_hat, 1.0, color=GREEN, alpha=0.08, lw=0)
    i1, i2 = int(np.searchsorted(lam, 0.66)), int(np.searchsorted(lam, 0.72))
    sub.annotate(r"$\hat{R}_n(\lambda)$", xy=(0.66, risk[i1]), xytext=(0.54, 0.085), fontsize=6, color=BLUE,
                 arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.5))
    sub.annotate("finite-sample\ncorrection", xy=(0.72, bound[i2]), xytext=(0.70, 0.145), fontsize=5.3,
                 color=BLUE, linespacing=1.0, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.5))
    sub.text(0.505, alpha + 0.004, r"target $\alpha$", fontsize=5.8, va="bottom")
    sub.text(lam_hat - 0.01, 0.128, r"$\hat{\lambda}$ (frozen)", fontsize=6, color=VERM, ha="right")
    sub.text((lam_hat + 1.0) / 2, 0.105, "valid thresholds", fontsize=5.2, color=GREEN, ha="center", rotation=90)
    sub.set_xlim(0.5, 1.0); sub.set_ylim(0, 0.17)
    sub.set_xticks([0.5, 0.75, 1.0]); sub.set_yticks([0, 0.05, 0.10, 0.15])
    sub.set_xlabel(r"threshold $\lambda$", fontsize=6, labelpad=1)
    sub.set_ylabel("slot-error rate", fontsize=6, labelpad=1)
    for spine in ("top", "right"):
        sub.spines[spine].set_visible(False)
    text(ax, x0 + 24, 6.2, r"$\hat{\lambda} = \inf\{\lambda: \frac{n}{n+1}\hat{R}_n(\lambda) + \frac{1}{n+1} \leq \alpha\}$",
         size=6.2)
    text(ax, x0 + 24, 2.4, r"guarantee: E[test-image risk] $\leq \alpha$", size=5.6, color=MUTED)


def panel_c(ax):
    x0 = 137
    text(ax, x0, 59, "c", size=9, weight="bold", ha="left")
    text(ax, x0 + 22, 59, "One threshold per source", size=7, weight="bold")
    rows = (("Source A", 0.88, GREEN), ("Source B", 0.93, GREEN), ("Source C", 0.91, GREEN))
    bx, bw = x0 + 3, 36
    for k, (name, lam, c) in enumerate(rows):
        y = 47 - k * 9.0
        text(ax, bx, y + 3.6, name, size=6, ha="left")
        ax.add_patch(Rectangle((bx, y - 1.0), bw, 2.0, fc="#EEEEEE", ec="none", zorder=1))
        frac = (lam - 0.5) / 0.5
        ax.add_patch(Rectangle((bx + frac * bw, y - 1.0), (1 - frac) * bw, 2.0, fc=c, alpha=0.35, ec="none", zorder=2))
        ax.plot([bx + frac * bw] * 2, [y - 2.0, y + 2.0], color=VERM, lw=1.0, zorder=3)
        text(ax, bx + frac * bw - 0.8, y + 3.6, rf"$\hat{{\lambda}}_{{\mathrm{{{name.split()[-1]}}}}}$", size=6,
             color=VERM, ha="right")
    y = 47 - 3 * 9.0
    ax.add_patch(Rectangle((bx, y - 1.0), bw, 2.0, fc="#EEEEEE", ec=GREY, lw=0.4, ls=(0, (2, 1.5)), zorder=1))
    text(ax, bx, y + 3.6, "Unseen source, or < 30 calibration images", size=5.6, ha="left", color=MUTED)
    text(ax, bx + bw / 2, y - 4.2, "no threshold: review every slot", size=5.6, color=VERM)
    text(ax, bx, 52.4, "0.5", size=4.8, color=GREY, ha="center"); text(ax, bx + bw, 52.4, "1.0", size=4.8,
                                                                       color=GREY, ha="center")
    text(ax, bx + bw / 2, 52.4, r"$\lambda$", size=5.5, color=GREY)
    text(ax, x0 + 1, 6.0, "illustrative thresholds", size=4.8, color=GREY, ha="left", style="italic")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("manuscript/figures/fig5_risk_control"))
    args = parser.parse_args()
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
    panel_a(ax); panel_b(fig, ax); panel_c(ax)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 600})):
        fig.savefig(args.out.with_suffix(ext), **kw)
    print(f"font={FONT}; wrote {args.out}.pdf/.svg/.png")


if __name__ == "__main__":
    main()
