"""Figure 4 (FDI-charting paper): how the gap-aware alignment charts one jaw, on a real validation radiograph.

Two steps, so the figure can be redrawn without the model cache:
  --extract  read the frozen-model cache of the validation partition (fusion_cache.py output), the frozen
             alignment parameters and the CRC fit, and write the numbers for one image to --data (JSON)
  (default)  draw the figure from --data

Panels: (a) the detected lower-jaw teeth at their real positions, charted by the reference, by appearance
fusion and by the alignment; (b) the alignment lattice: exact alignment marginal P(tooth i at position p) with the best
(Viterbi) path; (c) the gap term for the space after the first molar: which reading of the gap fits;
(d) the per-position composite confidence scores, against the risk-control threshold for a 2% target.
The example is a validation image (the partition the 11 alignment weights were fitted on); it was picked as a
radiograph with an interior gap where fusion is wrong and the alignment right. No test image is shown.
Double column, 180 x 105 mm. Okabe-Ito colours as in Figures 2 and 6 (vermillion = the alignment; green /
vermillion / sky blue = auto-filled / review / absent as in Figure 2); single-hue sequential map for (b).

    python scripts/figures/fig4_gap_alignment.py --extract --rows outputs/runbooks/gap_alignment/fusion_validation.pkl \
        --params outputs/runbooks/gap_alignment/gap_alignment_params.pt --risk outputs/metrics/chart_risk_gap_crc_a0.02.json \
        --image-id 2641 --data outputs/runbooks/gap_alignment/fig4_example.json
    python scripts/figures/fig4_gap_alignment.py --data outputs/runbooks/gap_alignment/fig4_example.json \
        --out manuscript/figures/fig4_gap_alignment
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MM = 1 / 25.4
INK, MUTED, GRID = "#222222", "#555555", "#E5E5E5"
ALIGN, AUTO, REVIEW, ABSENT, WRONG = "#D55E00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7"
LOWER = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]   # image left to right


# ------------------------------------------------------------------------------------------------ extract
def extract(args):
    import pickle
    import torch
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root / "scripts"))
    from opg_radchart.models.anatomy_decoder import gap_alignment as ga
    from opg_radchart.models.anatomy_decoder import slot_chart_v3 as s3

    frozen = torch.load(args.params, map_location="cpu", weights_only=False)
    ga.FLOOR = frozen["floor"]
    P = frozen["params"]
    rows = pickle.load(open(args.rows, "rb"))
    row = next(r for r in rows if int(r["item"]["image"]["id"]) == args.image_id)
    it = row["item"]
    st = it["structures"]
    # appearance fusion (beta 1.5, unused-structure penalty 8; chosen on validation)
    lp = row["log_ptr"].clone().double()
    lp[:, 1:] = lp[:, 1:] + 1.5 * row["log_fdi"].double().T
    fused = s3.decode_slot_chart_v3(lp, row["log_occ"], s3.assignable_mask(st), 8.0)
    gap = ga.decode(row, P)
    J = ga.jaw_inputs(row)[1]                                    # lower jaw
    offset = torch.zeros(len(J["tokens"]), 16, dtype=torch.float64, requires_grad=True)
    logz, _ = ga._lattice(J, {k: v.detach() for k, v in P.items()}, offset=offset)
    (marg,) = torch.autograd.grad(logz, offset)
    ref_ptr = [int(v) for v in it["targets"]["pointer"]]
    tok_ref = {}
    for slot in range(16, 32):
        if ref_ptr[slot] > 0:
            tok_ref[ref_ptr[slot] - 1] = LOWER[slot - 16]
    tok_slot = lambda recs: {r["token"]: r["fdi"] for r in recs[16:] if r["token"] is not None}
    gs, fs = tok_slot(gap), tok_slot(fused)
    teeth = [{"token": t, "bbox": st[t]["bbox"], "reference": tok_ref.get(t), "fused": fs.get(t), "alignment": gs.get(t)}
             for t in J["tokens"]]
    # spacing between every pair of neighbouring teeth, and the space each chart implies (learned widths)
    w = float(torch.tensor([st[t]["bbox"][2] for t in J["tokens"]]).median())
    c = {"incisor": float(P["c_inc"]), "canine": float(P["c_can"]), "premolar": float(P["c_pre"]), "molar": float(P["c_mol"])}
    kind = lambda f: "incisor" if f % 10 in (1, 2) else "canine" if f % 10 == 3 else "premolar" if f % 10 in (4, 5) else "molar"
    def implied(chart, a, b):
        if a not in chart or b not in chart:
            return None
        pa, pb = LOWER.index(chart[a]), LOWER.index(chart[b])
        if pb <= pa:
            return "inversion"
        return float(sum(c[kind(f)] for f in LOWER[pa + 1: pb]))
    pairs, totals = [], {"fused": 0.0, "alignment": 0.0}
    for a, b in zip(J["tokens"], J["tokens"][1:]):
        space = (st[b]["bbox"][0] - (st[a]["bbox"][0] + st[a]["bbox"][2])) / w
        e = {"fused": implied(fs, a, b), "alignment": implied(gs, a, b)}
        for k, v in e.items():
            if isinstance(v, float):
                totals[k] += -float(P["w_gap"]) * (space - v) ** 2
        pairs.append({"left": tok_ref.get(a), "right": tok_ref.get(b), "space_widths": space, "implied": e})
    risk_unused = None
    risk = json.loads(Path(args.risk).read_text(encoding="utf-8"))
    data = {"image_id": args.image_id, "source": it["image"].get("dataset_name"), "partition": "validation",
            "image_size": [it["image"]["width"], it["image"]["height"]], "teeth": teeth,
            "marginals": marg.tolist(), "positions": LOWER,
            "records": [{"fdi": r["fdi"], "occupancy": r["occupancy"], "score": r["score"],
                         "token": r["token"]} for r in gap[16:]],
            "reference_absent": [LOWER[s - 16] for s in range(16, 32) if ref_ptr[s] == 0],
            "gap": {"median_width_px": w, "w_gap": float(P["w_gap"]), "learned_widths": c, "pairs": pairs,
                    "total_gap_term": totals},
            "risk": {"alpha": risk["alpha"], "threshold": risk["fitted"]["threshold"]},
            "params_variant": frozen["variant"]}
    Path(args.data).parent.mkdir(parents=True, exist_ok=True)
    Path(args.data).write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"wrote {args.data}; totals {totals}"); [print(q) for q in pairs]


# ------------------------------------------------------------------------------------------------ plot
def plot(d, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import FancyBboxPatch, Rectangle

    font = next((f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
                 if any(f == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.labelsize": 6.6, "ytick.labelsize": 6.6, "axes.labelsize": 7.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(180 * MM, 118 * MM))
    axa = fig.add_axes((0.05, 0.60, 0.93, 0.34))
    axb = fig.add_axes((0.075, 0.10, 0.30, 0.33))
    cax = fig.add_axes((0.383, 0.10, 0.007, 0.33))
    axc = fig.add_axes((0.505, 0.10, 0.205, 0.33))
    axd = fig.add_axes((0.775, 0.10, 0.215, 0.33))

    teeth, pos = d["teeth"], d["positions"]
    # ---------------- (a) the jaw, three charts
    W, H = d["image_size"]
    x0 = min(t["bbox"][0] for t in teeth) - 15
    x1 = max(t["bbox"][0] + t["bbox"][2] for t in teeth) + 15
    top = min(t["bbox"][1] for t in teeth)
    hmax = max(t["bbox"][1] + t["bbox"][3] for t in teeth) - top
    scale = 1.0 / hmax                                   # boxes drawn in [0, 1] vertically, real x
    img = Path(d.get("image_file", "datasets/derived/unified_coco/v0.1.0/images/dual_labeled_2129_76e2ce658b.png"))
    if img.exists():                                     # the real radiograph behind the boxes
        from PIL import Image, ImageOps
        pad = 6
        with Image.open(img) as im:
            im = ImageOps.grayscale(im)
            cy0, cy1 = max(0, top - pad), min(im.height, top + hmax + pad)
            crop = im.crop((int(x0), int(cy0), int(x1), int(cy1)))
        axa.imshow(crop, cmap="gray", aspect="auto", interpolation="bilinear", zorder=0,
                   extent=(int(x0), int(x1), 1 - (int(cy1) - top) * scale, 1 - (int(cy0) - top) * scale))
    for t in teeth:
        x, y, w, h = t["bbox"]
        axa.add_patch(Rectangle((x, 1 - (y - top + h) * scale + 0.0), w, h * scale, fill=False,
                                ec="white" if img.exists() else "#0072B2", lw=0.8, zorder=2))
    rows = [("reference", "Reference"), ("fused", "Appearance fusion"), ("alignment", "Gap-aware alignment")]
    for k, (key, label) in enumerate(rows):
        yy = -0.28 - 0.30 * k
        axa.text(x0 - 6, yy, label, ha="right", va="center", fontsize=7.2,
                 color=ALIGN if key == "alignment" else INK, fontweight="bold" if key == "alignment" else "normal")
        for t in teeth:
            cx = t["bbox"][0] + t["bbox"][2] / 2
            v = t[key]
            txt = "–" if v is None else str(v)
            wrong = key != "reference" and v != t["reference"]
            if wrong:
                axa.add_patch(FancyBboxPatch((cx - 7.5, yy - 0.11), 15, 0.22, boxstyle="round,pad=0,rounding_size=2",
                                             fc=WRONG, ec="none", mutation_aspect=0.02))
            axa.text(cx, yy, txt, ha="center", va="center", fontsize=6.9, color="white" if wrong else INK,
                     fontweight="bold" if wrong else "normal")
    # gap annotation
    g = d["gap"]
    big = max(range(len(g["pairs"])), key=lambda k: g["pairs"][k]["space_widths"])
    ta, tb = teeth[big], teeth[big + 1]
    xa, xb = ta["bbox"][0] + ta["bbox"][2], tb["bbox"][0]
    axa.annotate("", (xa, 1.07), (xb, 1.07), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.6, shrinkA=0, shrinkB=0))
    axa.text((xa + xb) / 2, 1.13, f"gap {g['pairs'][big]['space_widths']:.2f} tooth widths", ha="center", va="bottom",
             fontsize=6.9)
    absent = [f for f in d["reference_absent"]]
    axa.text(x1, 1.13, "absent in reference: " + ", ".join(map(str, absent)), ha="right", va="bottom",
             fontsize=6.7, color=MUTED)
    axa.text(x0, 1.13, "image left = patient right", ha="left", va="bottom", fontsize=6.7, color=MUTED)
    axa.add_patch(FancyBboxPatch((x1 - 118, -1.22), 12, 0.16, boxstyle="round,pad=0,rounding_size=2", fc=WRONG, ec="none",
                                 mutation_aspect=0.02))
    axa.text(x1 - 103, -1.14, "differs from the reference", ha="left", va="center", fontsize=6.7, color=MUTED)
    axa.set_xlim(x0 - 105, x1 + 2); axa.set_ylim(-1.25, 1.25)
    axa.axis("off")
    axa.text(-0.045, 1.02, "a", transform=axa.transAxes, fontsize=9, fontweight="bold")
    axa.text(0.0, 1.02, "One lower jaw of a validation radiograph (Dual-labelled): tooth boxes at their image positions",
             transform=axa.transAxes, fontsize=7.5, fontweight="bold", va="bottom")

    # ---------------- (b) lattice
    M = np.array(d["marginals"])                         # [teeth in left-to-right order, 16]
    cmap = LinearSegmentedColormap.from_list("blues", ["#FFFFFF", "#CFE3F2", "#6BAED6", "#2171B5", "#08306B"])
    axb.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    path = [(i, pos.index(t["alignment"])) for i, t in enumerate(teeth) if t["alignment"] is not None]
    axb.plot([p for _, p in path], [i for i, _ in path], color=ALIGN, lw=1.0, zorder=3)
    axb.scatter([p for _, p in path], [i for i, _ in path], s=9, color=ALIGN, ec="white", lw=0.4, zorder=4)
    charted = {t["alignment"] for t in teeth}
    for j, f in enumerate(pos):
        if f not in charted:
            axb.add_patch(Rectangle((j - 0.5, -1.45), 1, 0.7, fc=ABSENT, ec="white", lw=0.6, clip_on=False))
    axb.text(8.5, -1.1, "charted absent", ha="center", va="center", fontsize=6.3, color=MUTED)
    axb.set_xticks(range(16), [str(f) for f in pos], rotation=0)
    axb.set_yticks(range(len(teeth)), [f"{t['reference']}" for t in teeth])
    axb.set_xlabel("FDI position (lower jaw, image order)", labelpad=1.5)
    axb.set_ylabel("detected tooth (reference number)", labelpad=1.5)
    axb.set_ylim(len(teeth) - 0.5, -1.5)
    for s in ("top", "right"):
        axb.spines[s].set_visible(False)
    axb.tick_params(length=1.5, pad=1)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), cax=cax)
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=5.4, length=1.5, width=0.4, pad=1)
    cb.set_label("alignment marginal P(tooth at position)", fontsize=6.7, labelpad=2)
    fig.text(0.012, 0.475, "b", fontsize=9, fontweight="bold")
    fig.text(0.04, 0.475, "Alignment lattice and best path", fontsize=7.5, fontweight="bold")

    # ---------------- (c) measured spacing vs the spacing each chart implies
    pr = g["pairs"]
    xs = np.arange(len(pr))
    meas = [q["space_widths"] for q in pr]
    axc.axhline(0, color=GRID, lw=0.6, zorder=1)
    for k, q in enumerate(pr):
        f, al = q["implied"]["fused"], q["implied"]["alignment"]
        if isinstance(f, float) and abs(f - meas[k]) > 0.3:
            axc.plot([k, k], [meas[k], f], color="#0072B2", lw=0.6, ls=(0, (2, 1.5)), zorder=2)
        if isinstance(al, float) and abs(al - meas[k]) > 0.3:
            axc.plot([k, k], [meas[k], al], color=ALIGN, lw=0.6, ls=(0, (2, 1.5)), zorder=2)
    axc.scatter(xs, meas, s=14, color=INK, zorder=4, label="measured gap")
    fx = [k for k, q in enumerate(pr) if isinstance(q["implied"]["fused"], float)]
    axc.scatter([k + 0.14 for k in fx], [pr[k]["implied"]["fused"] for k in fx], s=14, marker="o", color="#0072B2",
                ec="white", lw=0.4, zorder=5, label="implied by fusion")
    ax_ = [k for k, q in enumerate(pr) if isinstance(q["implied"]["alignment"], float)]
    axc.scatter([k - 0.14 for k in ax_], [pr[k]["implied"]["alignment"] for k in ax_], s=16, marker="^", color=ALIGN,
                ec="white", lw=0.4, zorder=5, label="implied by alignment")
    for k, q in enumerate(pr):
        if q["implied"]["fused"] == "inversion":
            axc.text(k, -0.3, "fusion:\norder\ninversion", ha="center", va="top", fontsize=5.7, color="#0072B2",
                     linespacing=1.0)
    axc.set_xticks(xs, [f"{q['left']}|{q['right']}" for q in pr], rotation=90, fontsize=5.9)
    axc.set_ylim(-1.35, 1.95)
    axc.set_ylabel("space between neighbours (tooth widths)", labelpad=1.5)
    axc.yaxis.grid(True, color=GRID, lw=0.4); axc.set_axisbelow(True); axc.tick_params(length=1.5, pad=1)
    axc.legend(loc="upper right", ncol=1, frameon=False, fontsize=6.1, handletextpad=0.2,
               borderaxespad=0.2, labelspacing=0.15)
    tot = g["total_gap_term"]
    axc.text(0.98, 0.03, f"gap term summed over the jaw:\nalignment {tot['alignment']:.2f}, fusion {tot['fused']:.2f}",
             transform=axc.transAxes, ha="right", va="bottom", fontsize=5.9, color=INK)
    fig.text(0.425, 0.475, "c", fontsize=9, fontweight="bold")
    fig.text(0.453, 0.475, "Does the chart fit the spacing?", fontsize=7.5, fontweight="bold")

    # ---------------- (d) per-position probability
    recs = d["records"]
    lam = d["risk"]["threshold"]
    for j, r in enumerate(recs):
        color = AUTO if r["score"] >= lam else REVIEW
        axd.bar([j], [r["score"]], width=0.72, color=color, zorder=2)
        if r["occupancy"] == "absent":
            axd.add_patch(Rectangle((j - 0.36, -0.215), 0.72, 0.05, fc=ABSENT, ec="none", clip_on=False))
    axd.axhline(lam, color=INK, lw=0.6, ls=(0, (3, 2)))
    axd.text(-0.4, lam + 0.012, rf"$\hat{{\lambda}}$ = {lam:.3f} (2% target)", ha="left", va="bottom", fontsize=6.3)
    axd.set_xticks(range(16), [str(r["fdi"]) for r in recs], fontsize=6.0, rotation=90)
    axd.set_ylim(0, 1.08); axd.set_xlim(-0.6, 15.6)
    axd.set_ylabel("confidence of the charted state", labelpad=1.5)
    axd.yaxis.grid(True, color=GRID, lw=0.4); axd.set_axisbelow(True); axd.tick_params(length=1.5, pad=1)
    n_auto = sum(r["score"] >= lam for r in recs)
    from matplotlib.patches import Patch
    axd.legend(handles=[Patch(color=AUTO, label=f"auto-filled ({n_auto})"),
                        Patch(color=REVIEW, label=f"review ({16 - n_auto})"),
                        Patch(color=ABSENT, label="absent")],
               loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, frameon=False, fontsize=6.1,
               handlelength=0.8, handletextpad=0.25, columnspacing=0.5, borderaxespad=0.1)
    fig.text(0.725, 0.475, "d", fontsize=9, fontweight="bold")
    fig.text(0.753, 0.475, "Output per position", fontsize=7.5, fontweight="bold")

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 600})):
        fig.savefig(out.with_suffix(ext), **kw)
    print(f"font={font}; wrote {out}.pdf/.svg/.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--params", type=Path)
    parser.add_argument("--risk", type=Path)
    parser.add_argument("--image-id", type=int, default=2641)
    parser.add_argument("--data", type=Path, default=Path("outputs/runbooks/gap_alignment/fig4_example.json"))
    parser.add_argument("--out", type=Path, default=Path("manuscript/figures/fig4_gap_alignment"))
    args = parser.parse_args()
    if args.extract:
        extract(args)
    else:
        plot(json.loads(args.data.read_text(encoding="utf-8")), args.out)


if __name__ == "__main__":
    main()
