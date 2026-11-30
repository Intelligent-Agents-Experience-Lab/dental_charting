"""Figure 7 (FDI-charting paper v3): risk-coverage and guarantee check on the frozen risk-control test partition.
(Derived from fig10_risk_control.py: alpha labels at the same point are merged, and the coverage jump caused by
score saturation is located from the curve and annotated.)

Inputs are calibrate_chart_risk.py reports (alpha and pooled/Mondrian are read from each report;
the risk-coverage curve is read from the matching <report>.risk_coverage.csv):
    --run "Slot model=outputs/metrics/chart_risk_slot_a0.02.json"          (repeat for each alpha / mode / method)
    --loso "AKU=outputs/metrics/chart_risk_slot_a0.05_loso_AKU.json"         (optional, leave-one-source-out)
Double column, 180 x 58 mm. No numbers are typed by hand.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

MM = 1 / 25.4
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
INK = "#222222"
GROUP_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#999999"]
SOURCE_NAMES = {"AKUDENTAL": "AKU", "Dual-labeled": "Dual-labelled", "HITL Teeth Segmentation": "HITL"}


def load_run(path: Path):
    report = json.loads(path.read_text(encoding="utf-8"))
    curve = []
    csv_path = path.with_suffix(".risk_coverage.csv")
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as handle:
            curve = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
    return report, curve


def plot(runs, loso, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager
    from matplotlib.lines import Line2D

    font = next((f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
                 if any(f == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.labelsize": 6.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(180 * MM, 58 * MM))
    axa = fig.add_axes((0.06, 0.24, 0.25, 0.68))
    axb = fig.add_axes((0.39, 0.24, 0.25, 0.68))
    axc = fig.add_axes((0.72, 0.24, 0.26, 0.68))
    methods = list(dict.fromkeys(m for m, _, _ in runs))
    named = {"Slot model": "#56B4E9", "Gap-aware alignment": "#D55E00"}   # same hues as Figure 6
    color = {m: named.get(m, COLORS[i % len(COLORS)]) for i, m in enumerate(methods)}

    # (a) risk-coverage on the test partition, one curve per method (the curve does not depend on alpha)
    drawn = set()
    for method, report, curve in runs:
        if curve and method not in drawn:
            cov = [r["test_coverage"] for r in curve]
            err = [r["test_slot_error_rate"] for r in curve]
            axa.plot(cov, err, color=color[method], lw=1.0)
            drawn.add(method)
    points = defaultdict(list)
    for method, report, curve in runs:
        if not report.get("mondrian"):
            t = report["test"]
            points[(method, round(t["coverage"], 4), round(t["slot_error_rate"], 4))].append(report["alpha"])
    for (method, cov, err), alist in points.items():
        axa.plot([cov], [err], "o", ms=3.6, color=color[method], zorder=3)
        below = methods.index(method) % 2 == 1 and err > 0.01   # second method: labels below the point
        axa.annotate("α = " + ", ".join(f"{a:g}" for a in sorted(alist)), (cov, err),
                     xytext=((-4 if cov > 0.5 else 3), (-9 if below else 3)),
                     textcoords="offset points", fontsize=5.4, color=INK, ha="right" if cov > 0.5 else "left")
    # locate the saturation jump: the largest coverage step between neighbouring thresholds
    for method, report, curve in runs:
        if curve:
            steps = sorted(curve, key=lambda r: r["threshold"])
            jumps = [(steps[i]["test_coverage"] - steps[i + 1]["test_coverage"], steps[i], steps[i + 1])
                     for i in range(len(steps) - 1)]
            gap, lo, hi = max(jumps, key=lambda j: j[0])
            if gap > 0.3:
                axa.annotate(f"{method}: {gap:.0%} of slots score\nbetween {lo['threshold']:.3f} and {hi['threshold']:.3f}\n(scores saturate near 1)",
                             (hi["test_coverage"] + gap / 2, (lo["test_slot_error_rate"] + hi["test_slot_error_rate"]) / 2),
                             xytext=(0.08, 0.74), textcoords="axes fraction", fontsize=5.4, color=INK,
                             arrowprops=dict(arrowstyle="-", color="#777777", lw=0.5))
            break
    axa.set_xlabel("coverage (fraction of slots auto-filled)", labelpad=1.5)
    axa.set_ylabel("test slot-error rate", labelpad=1.5)
    axa.set_xlim(0, 1); axa.set_ylim(bottom=0)

    # (b) realised risk against target
    alphas = sorted({r["alpha"] for _, r, _ in runs} | {r["alpha"] for _, r in loso})
    if alphas:
        top = max(alphas) * 1.6
        axb.plot([0, top], [0, top], color="#222222", lw=0.6, ls=(0, (3, 2)))
    for method, report, _ in runs:
        marker = "^" if report.get("mondrian") else "o"
        y = report["test"]["slot_error_rate"]
        axb.plot([report["alpha"]], [y], marker, ms=4, color=color[method])
    for source, report in loso:
        y = report["test"]["slot_error_rate"]
        axb.plot([report["alpha"]], [y], "o", ms=4, mfc="white", mec="#222222", mew=0.8)
        if y > report["alpha"]:
            axb.annotate(SOURCE_NAMES.get(source, source), (report["alpha"], y), xytext=(3, 0),
                         textcoords="offset points", fontsize=5.4, color="#D55E00", va="center")
    axb.set_xlabel(r"target $\alpha$", labelpad=1.5)
    axb.set_ylabel("realised test slot-error", labelpad=1.5)
    axb.set_xlim(left=0); axb.set_ylim(bottom=0)
    axb.text(0.97, 0.04, "above the line =\nguarantee not met", transform=axb.transAxes, fontsize=5.4,
             color="#555555", va="bottom", ha="right", linespacing=1.0)

    # (c) coverage per source at each alpha (pooled threshold, last method given)
    first = methods[-1] if methods else None
    per = defaultdict(dict)
    for method, report, _ in runs:
        if method == first and not report.get("mondrian"):
            for g, r in report["test"].get("by_group", {}).items():
                per[g][report["alpha"]] = r["coverage"]
    groups = sorted(per, key=lambda g: SOURCE_NAMES.get(g, g))
    if groups:
        xs = np.arange(len(alphas))
        w = 0.8 / len(groups)
        for j, g in enumerate(groups):
            vals = [per[g].get(a, np.nan) for a in alphas]
            axc.bar(xs - 0.4 + (j + 0.5) * w, vals, width=w * 0.92, color=GROUP_COLORS[j % len(GROUP_COLORS)],
                    label=SOURCE_NAMES.get(g, g))
        axc.set_xticks(xs, [f"{a:g}" for a in alphas])
        axc.legend(frameon=False, fontsize=5.4, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=0.8)
    axc.set_xlabel(r"target $\alpha$", labelpad=1.5)
    axc.set_ylabel("coverage", labelpad=1.5)
    axc.set_ylim(0, 1)

    for ax, letter in zip((axa, axb, axc), "abc"):
        ax.text(-0.22, 1.03, letter, transform=ax.transAxes, fontsize=9, fontweight="bold")
        ax.yaxis.grid(True, color="#E5E5E5", lw=0.4); ax.set_axisbelow(True); ax.tick_params(length=2, pad=1.5)
    handles = [Line2D([], [], color=color[m], lw=1.0, marker="o", ms=3.4, label=m) for m in methods]
    handles += [Line2D([], [], color="#555555", marker="o", ls="", ms=3.6, label="pooled"),
                Line2D([], [], color="#555555", marker="^", ls="", ms=3.6, label="source-stratified")]
    if loso:
        handles.append(Line2D([], [], color="#222222", marker="o", ls="", ms=3.6, mfc="white",
                              label="leave one source out"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=6,
               bbox_to_anchor=(0.5, 0.0))
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 600})):
        fig.savefig(out.with_suffix(ext), **kw)
    print(f"font={font}; wrote {out}.pdf/.svg/.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help="method label=path to chart_risk JSON")
    parser.add_argument("--loso", action="append", default=[], help="held-out source=path to chart_risk JSON")
    parser.add_argument("--out", type=Path, default=Path("manuscript/figures/fig7_risk_coverage"))
    args = parser.parse_args()
    runs = []
    for spec in args.run:
        method, path = spec.split("=", 1)
        report, curve = load_run(Path(path))
        runs.append((method, report, curve))
    loso = []
    for spec in args.loso:
        source, path = spec.split("=", 1)
        loso.append((source, load_run(Path(path))[0]))
    plot(runs, loso, args.out)


if __name__ == "__main__":
    main()
