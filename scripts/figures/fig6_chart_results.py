"""Figure 6 (FDI-charting paper v3): chart accuracy on the internal test set and the external
dentist-annotated set, where the errors come from, and the dentist's adjudication of block shifts.

Every number is read from the evaluation outputs; nothing is typed by hand.
    --internal  train_slot_chart.py --evaluate output on the 265-image internal test set
    --external  the same on the 100 dentist-annotated OralXrays-9 radiographs
    --fusion    fusion_eval.py output (fused rows: test265/fused, doctor100/fused)
    --verdicts  doctor_verdicts.csv from the block-shift review (one quadrant code per token: R/M/B, other = undecided)
Double column, 180 x 100 mm. Palette checked with the dataviz validator (Okabe-Ito subset, all checks pass;
contrast relief by direct labels and the legend).

    python scripts/figures/fig6_chart_results.py \
        --internal outputs/metrics/anatomy/slot_chart_evaluation_test.json \
        --external outputs/metrics/anatomy/slot_chart_evaluation_doctor_oralx100.json \
        --fusion outputs/runbooks/slot_chart_v3/fusion_results.json \
        --verdicts outputs/runbooks/slot_chart_v3/doctor_verdicts.csv \
        --out manuscript/figures/fig6_chart_results
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

MM = 1 / 25.4
# geometry, classifier, slot model, slot model + fusion (fixed order; validated)
METHODS = [("geometry_rule_baseline", "Geometry rule", "#CC79A7", "s"),
           ("learned_fdi_baseline", "Learned FDI classifier", "#E69F00", "D"),
           ("slot_chart", "Slot model", "#56B4E9", "o"),
           ("fused", "Appearance fusion", "#0072B2", "o"),
           ("gap", "Gap-aware alignment", "#D55E00", "^")]
SETS = [("internal", "Internal test\n(265)", "test265"), ("external", "Dentist set\n(100)", "doctor100"),
        ("aku", "Karachi-OPG250\n(248)", "aku250")]
VERDICT = [("R", "reference correct", "#0072B2"), ("M", "model correct", "#009E73"),
           ("B", "both wrong", "#CC79A7"), ("U", "undecided", "#999999")]  # vermillion is reserved for the alignment
INK, MUTED, GRID = "#222222", "#555555", "#E5E5E5"


def est(m):
    return m["estimate"], m["estimate"] - m["ci_low"], m["ci_high"] - m["estimate"]


def block(evals, fusion, set_key, fusion_key, method):
    """Overall metrics for one method on one set; None when that set has no result for it."""
    if set_key == "aku":
        aku = evals.get("aku_results") or {}
        key = {"slot_chart": "v2_slot", "fused": "fused", "gap": "gap_alignment"}.get(method)
        if key:
            return aku.get(key)
        ev = evals.get("aku_eval")
        return ev[method]["overall"] if ev and method in ev else None
    if method == "fused":
        return fusion["test"].get(f"{fusion_key}/fused")
    if method == "gap":
        return (evals.get("gap") or {}).get("final", {}).get(fusion_key, {}).get("gap_alignment")
    return evals[set_key][method]["overall"]


def plot(evals, fusion, verdicts, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D

    font = next((f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
                 if any(f == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.labelsize": 6.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(180 * MM, 100 * MM))
    axa = fig.add_axes((0.065, 0.56, 0.26, 0.36))
    axb = fig.add_axes((0.40, 0.56, 0.26, 0.36))
    axc = fig.add_axes((0.735, 0.56, 0.255, 0.36))
    axd = fig.add_axes((0.065, 0.10, 0.925, 0.22))

    # (a, b) slot accuracy and all-slots-correct, point + 95% CI
    for ax, metric, ylabel, ylim in ((axa, "slot_accuracy", "slot accuracy", (0.55, 1.0)),
                                     (axb, "all_slots_correct_image_rate", "all slots correct (share of images)", (0, 0.9))):
        sets = [st for st in SETS if any(block(evals, fusion, st[0], st[2], m[0]) for m in METHODS)]
        for s, (set_key, set_label, fkey) in enumerate(sets):
            for k, (method, label, color, marker) in enumerate(METHODS):
                b = block(evals, fusion, set_key, fkey, method)
                if not b or metric not in b:
                    continue
                e, lo, hi = est(b[metric])
                x = s + (k - 2) * 0.15
                ax.errorbar([x], [e], yerr=[[lo], [hi]], fmt=marker, ms=3.6, color=color, mec="white", mew=0.4,
                            elinewidth=0.8, capsize=1.5, capthick=0.6, zorder=3)
                if method in ("gap", "learned_fdi_baseline"):
                    ax.annotate(f"{e:.3f}" if metric == "slot_accuracy" else f"{e:.0%}", (x, e + hi),
                                xytext=(0, 2.0), textcoords="offset points", ha="center", fontsize=5.2, color=INK)
        ax.set_xticks(range(len(sets)), [lab for _, lab, _ in sets])
        ax.set_xlim(-0.55, len(sets) - 0.45); ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, labelpad=1.5)

    # (c) where the errors come from: internal test, per image
    kinds = [("false_absent_per_image", "false\nabsent"), ("false_present_per_image", "false\npresent"),
             ("wrong_number_or_state_per_image", "wrong\nnumber"), ("unknown_slots_per_image", "un-\ndecided")]
    shown = [m for m in METHODS if m[0] in ("learned_fdi_baseline", "slot_chart", "fused", "gap")]
    for j, (key, _) in enumerate(kinds):
        for k, (method, label, color, marker) in enumerate(shown):
            b = block(evals, fusion, "internal", "test265", method)
            if not b or key not in b:
                continue
            e, lo, hi = est(b[key])
            x = j + (k - 1.5) * 0.19
            axc.bar([x], [e], width=0.17, color=color, zorder=2)
            axc.errorbar([x], [e], yerr=[[lo], [hi]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2,
                         capthick=0.5, zorder=3)
            if key == "unknown_slots_per_image" and e > 1:
                axc.annotate(f"{e:.1f}", (x, e + hi), xytext=(0, 1.5), textcoords="offset points", ha="center",
                             fontsize=5.2, color=INK)
    axc.set_xticks(range(len(kinds)), [lab for _, lab in kinds], fontsize=5.4)
    axc.set_ylabel("slots per image (internal test)", labelpad=1.5)
    axc.set_ylim(bottom=0)

    for ax, letter in zip((axa, axb, axc), "abc"):
        ax.text(-0.24, 1.06, letter, transform=ax.transAxes, fontsize=9, fontweight="bold")
        ax.yaxis.grid(True, color=GRID, lw=0.4); ax.set_axisbelow(True); ax.tick_params(length=2, pad=1.5)
    handles = [Line2D([], [], color=c, marker=m, ls="", ms=4, mec="white", mew=0.4, label=lab)
               for _, lab, c, m in METHODS]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 0.465))

    # (d) block-shift adjudication: one stacked bar of quadrant verdicts, 2 px surface gaps, direct labels
    counts = Counter()
    for code in verdicts:
        counts[code if code in ("R", "M", "B") else "U"] += 1
    total = sum(counts.values())
    left = 0.0
    for code, label, color in VERDICT:
        n = counts.get(code, 0)
        if not n:
            continue
        axd.barh([0], [n], left=left, height=0.55, color=color, ec="white", lw=1.0, zorder=2)
        mid = left + n / 2
        inside = n / total > 0.06
        if inside:
            axd.text(mid, 0, f"{label}\n{n} ({n / total:.0%})", ha="center", va="center", fontsize=5.8,
                     color="white", linespacing=1.1)
        else:                                   # small segment: label above, right-aligned to its segment end
            axd.plot([mid, mid], [0.3, 0.42], color=MUTED, lw=0.4)
            axd.text(left + n if code == "U" else mid, 0.45, f"{label} {n} ({n / total:.0%})",
                     ha="right" if code == "U" else "center", va="bottom", fontsize=5.6, color=INK)
        left += n
    axd.set_xlim(0, total); axd.set_ylim(-0.35, 0.75)
    axd.set_yticks([]); axd.spines["left"].set_visible(False)
    axd.set_xlabel(f"shifted quadrants judged by a dentist (n = {total}, from {len(verdicts.rows)} validation radiographs)",
                   labelpad=1.5)
    axd.tick_params(length=2, pad=1.5)
    axd.text(-0.035, 1.12, "d", transform=axd.transAxes, fontsize=9, fontweight="bold")
    axd.text(0.0, 1.12, "Block shifts between model and public reference: who was right?", transform=axd.transAxes,
             fontsize=6.5, fontweight="bold", va="bottom")

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 600})):
        fig.savefig(out.with_suffix(ext), **kw)
    print(f"font={font}; wrote {out}.pdf/.svg/.png; verdicts {dict(counts)}")


class Verdicts(list):
    rows: list


def read_verdicts(path: Path) -> Verdicts:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    v = Verdicts(code for r in rows for code in r["quadrant_verdicts"].split())
    v.rows = rows
    return v


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--internal", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--fusion", type=Path, required=True)
    parser.add_argument("--verdicts", type=Path, required=True)
    parser.add_argument("--gap", type=Path, help="gap_results.json (frozen alignment on the test sets)")
    parser.add_argument("--aku-results", type=Path, help="aku_results.json (slot, fusion, alignment on AKU-OPG250)")
    parser.add_argument("--aku-eval", type=Path, help="train_slot_chart.py --evaluate output on AKU-OPG250 (baselines)")
    parser.add_argument("--out", type=Path, default=Path("manuscript/figures/fig6_chart_results"))
    args = parser.parse_args()
    load = lambda p: json.loads(p.read_text(encoding="utf-8")) if p and p.exists() else None
    evals = {"internal": load(args.internal), "external": load(args.external), "gap": load(args.gap),
             "aku_results": load(args.aku_results), "aku_eval": load(args.aku_eval)}
    fusion = json.loads(args.fusion.read_text(encoding="utf-8"))
    plot(evals, fusion, read_verdicts(args.verdicts), args.out)


if __name__ == "__main__":
    main()
