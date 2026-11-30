"""Supplementary Figure S2: per-source risk-coverage curves of the alignment-based scores (risk-control test half and the
two external sets as unseen sites), with the pooled CRC thresholds for alpha = 0.01, 0.02, 0.05.
    python scripts/figures/figS2_risk_by_source.py --data outputs/runbooks/media_analyses/risk_revision.json --out manuscript/figures/figS2_risk_by_source"""
import argparse, json
from pathlib import Path
MM = 1 / 25.4
COL = {"all": ("Internal half, all sources", "#222222", "-"), "AKUDENTAL": ("AKU Dental", "#E69F00", "-"), "DENTEX": ("DENTEX", "#56B4E9", "-"),
       "Dual-labeled": ("Dual-labelled", "#009E73", "-"), "HITL Teeth Segmentation": ("HITL", "#CC79A7", "-"),
       "dentist100 (unseen site)": ("Dentist set (unseen)", "#0072B2", "--"), "karachi248 (unseen site)": ("Karachi-OPG250 (unseen)", "#D55E00", "--")}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8.5, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    d = json.loads(a.data.read_text())["gap"]
    th = {al: d["results"][f"crc_position@{al}"]["risk_test (internal sources)"]["threshold"] for al in ("0.01", "0.02", "0.05")}
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 88 * MM))
    for k, (lab, c, ls) in COL.items():
        cur = d["curves"][k]
        T = [x[0] for x in cur]; cov = [100 * x[1] for x in cur]
        for ax, idx in zip(axes, (3, 2)):
            ax.plot(cov, [100 * x[idx] for x in cur], color=c, ls=ls, lw=1.1 if k == "all" else 0.9, label=lab)
            for al, t in th.items():
                j = min(range(len(T)), key=lambda i: abs(T[i] - t))
                ax.plot(cov[j], 100 * cur[j][idx], "o", ms=3.4, color=c)
    for ax, ylab, letter in zip(axes, ("wrong automatic entries per assessable position (%)", "error among filled positions (%)"), "ab"):
        ax.set_xlabel("positions filled automatically (%)"); ax.set_ylabel(ylab); ax.set_xlim(0, 100); ax.set_ylim(0, 10)
        ax.yaxis.grid(True, color="#E5E5E5", lw=0.4); ax.text(-0.13, 1.03, letter, transform=ax.transAxes, fontsize=9, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=7.2, loc="upper left")
    fig.tight_layout(); a.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"): fig.savefig(a.out.with_suffix(ext), dpi=400)
    print("wrote", a.out)
if __name__ == "__main__": main()
