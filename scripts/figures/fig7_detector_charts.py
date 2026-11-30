"""Figure 7: chart accuracy end to end on detector boxes, against two 32-class FDI numbering detectors.

Every number is read from the evaluation outputs; nothing is typed by hand.
    --final     evaluate_detector_charts.py final.json with the retrained structure detector (b4)
    --first     the first final.json (original structure detector b2); shown for the alignment only
Double column, 180 x 70 mm; Okabe-Ito colours as in Figure 6 (vermillion reserved for the alignment).

    python scripts/figures/fig7_detector_charts.py \
        --final outputs/metrics/detector_charts_exhaustive/final.json \
        --first outputs/metrics/detector_charts/final.json \
        --out manuscript/figures/fig7_detector_charts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MM = 1 / 25.4
METHODS = [("slot_chart", "Slot model", "#56B4E9", "o"),
           ("fused", "Appearance fusion", "#0072B2", "o"),
           ("gap", "Gap-aware alignment", "#D55E00", "^"),
           ("fdi_maskrcnn", "FDI Mask R-CNN", "#009E73", "s"),
           ("fdi_yolo26", "FDI YOLO26m", "#CC79A7", "D")]
SETS = [("test265", "Internal\n(265)"), ("doctor100", "Dentist\n(100)"), ("karachi248", "Karachi\n(248)")]
INK, GRID = "#222222", "#E5E5E5"


def est(m):
    return m["estimate"], m["estimate"] - m["ci_low"], m["ci_high"] - m["estimate"]


def recall(block, prefix):
    """Recall at the threshold chosen for the method that uses these boxes."""
    q = block["detector_quality"]
    return next(v["recall"] for k, v in q.items() if k.startswith(prefix))


def plot(final, first, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D

    font = next((f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
                 if any(f == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(180 * MM, 84 * MM))
    axa = fig.add_axes((0.065, 0.24, 0.26, 0.68))
    axb = fig.add_axes((0.40, 0.24, 0.26, 0.68))
    axc = fig.add_axes((0.735, 0.24, 0.255, 0.68))

    for ax, metric, ylabel, ylim in ((axa, "slot_accuracy", "slot accuracy", (0.75, 1.0)),
                                     (axb, "all_slots_correct_image_rate", "all slots correct (share of images)", (0, 0.65))):
        for s, (key, _) in enumerate(SETS):
            for k, (method, _, color, marker) in enumerate(METHODS):
                e, lo, hi = est(final["sets"][key]["methods"][method][metric])
                x = s + (k - 2) * 0.15
                ax.errorbar([x], [e], yerr=[[lo], [hi]], fmt=marker, ms=4.4, color=color, mec="white", mew=0.4,
                            elinewidth=0.8, capsize=1.5, capthick=0.6, zorder=3)
                if method in ("gap", "fdi_yolo26"):
                    ax.annotate(f"{e:.3f}" if metric == "slot_accuracy" else f"{e:.0%}", (x, e + hi),
                                xytext=(-1 if method == "gap" else 1, 2.0), textcoords="offset points",
                                ha="right" if method == "gap" else "left", fontsize=6.3, color=INK)
            e = first["sets"][key]["methods"]["gap"][metric]["estimate"]   # original detector: alignment only
            if ylim[0] <= e <= ylim[1]:
                ax.plot([s], [e], marker="^", ms=4.4, mfc="white", mec="#D55E00", mew=0.7, ls="", zorder=3)
        ax.set_xticks(range(len(SETS)), [lab for _, lab in SETS])
        ax.set_xlim(-0.55, len(SETS) - 0.45); ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, labelpad=1.5)

    bars = [("original structure detector", "#BBBBBB", first, "structure_detector"),
            ("retrained structure detector", "#D55E00", final, "structure_detector"),
            ("FDI Mask R-CNN", "#009E73", final, "fdi_maskrcnn"),
            ("FDI YOLO26m", "#CC79A7", final, "fdi_yolo26")]
    for s, (key, _) in enumerate(SETS):
        for k, (_, color, src, prefix) in enumerate(bars):
            r = recall(src["sets"][key], prefix)
            x = s + (k - 1.5) * 0.19
            axc.bar([x], [r], width=0.17, color=color, zorder=2)
            if r < 0.5:
                axc.annotate(f"{r:.2f}", (x, r), xytext=(0, 1.5), textcoords="offset points", ha="center",
                             fontsize=6.3, color=INK)
    axc.set_xticks(range(len(SETS)), [lab for _, lab in SETS])
    axc.set_ylim(0, 1.42); axc.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); axc.set_ylabel("tooth recall at IoU 0.5", labelpad=1.5)

    for ax, letter in zip((axa, axb, axc), "abc"):
        ax.text(-0.24, 1.04, letter, transform=ax.transAxes, fontsize=9, fontweight="bold")
        ax.yaxis.grid(True, color=GRID, lw=0.4); ax.set_axisbelow(True); ax.tick_params(length=2, pad=1.5)
    handles = [Line2D([], [], color=c, marker=m, ls="", ms=4, mec="white", mew=0.4, label=lab) for _, lab, c, m in METHODS]
    handles.append(Line2D([], [], marker="^", ms=4, mfc="white", mec="#D55E00", mew=0.7, ls="",
                          label="alignment, original detector"))
    fig.legend(handles=handles, loc="lower left", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.06, 0.0))
    from matplotlib.patches import Patch
    axc.legend(handles=[Patch(color=c, label=lab) for lab, c, _, _ in bars], loc="upper center", frameon=False,
               fontsize=5.9, ncol=2, handlelength=0.9, columnspacing=0.6, handletextpad=0.3, bbox_to_anchor=(0.5, 1.02))

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 600})):
        fig.savefig(out.with_suffix(ext), **kw)
    print(f"font={font}; wrote {out}.pdf/.svg/.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("manuscript/figures/fig7_detector_charts"))
    args = parser.parse_args()
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))
    plot(load(args.final), load(args.first), args.out)


if __name__ == "__main__":
    main()
