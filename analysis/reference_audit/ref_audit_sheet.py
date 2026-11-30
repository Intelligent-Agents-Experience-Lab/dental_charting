"""Blinded reference audit for the test references (v1, 2026-11-06).

Part R (52 radiographs): every test radiograph whose public reference gives one FDI number to two different teeth
(internal 17, dentist set 23, Karachi-OPG250 12). Part C (30 radiographs): a random control sample of fully referenced
test radiographs, 10 per set (seed 20261106). Only the reference numbering is shown - never a model's - and the two
parts are interleaved in random order, so the reviewer cannot tell which radiographs were flagged.
Two dentists review independently (one form each); disagreements are then resolved by consensus.
For each quadrant: Correct / Wrong (write the correct numbers on the chart) / Cannot tell.

    python ref_audit_sheet.py <workdir> <repo> <out_dir>
"""
import csv, json, random, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from PIL import Image
W, REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(W / "ana"))
import lib  # noqa: E402
from opg_radchart.models.anatomy_decoder.slot_chart import STRUCTURE_TO_OCCUPANCY
FDI = lib.FDI_SLOTS
UPPER = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]
QNAME = {1: "upper right (1x)", 2: "upper left (2x)", 3: "lower left (3x)", 4: "lower right (4x)"}
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9})
SEED = 20261106
ROOTS = {"test265": REPO / "datasets/derived/unified_coco/v0.1.0", "doctor100": REPO / "datasets/derived/unified_coco/v0.1.0",
         "aku250": REPO / "datasets/derived/aku_opg250/v0.1.1"}
SETNAME = {"test265": "internal test", "doctor100": "dentist set", "aku250": "Karachi-OPG250"}
def draw_chart(ax, y, label, chart_map, highlight):
    ax.text(-0.6, y + 0.45, label, ha="right", va="center", fontsize=10, fontweight="bold")
    for row, fdis in enumerate((UPPER, LOWER)):
        for k, f in enumerate(fdis):
            x = k + (0.3 if k >= 8 else 0)
            yy = y - row * 1.05
            st = chart_map.get(f, "?")
            ax.add_patch(Rectangle((x, yy), 0.92, 0.92, fc={"present": "#FFFFFF", "absent": "#D9D9D9", "?": "#F3F3F3"}[st],
                                   ec="#C62828" if f in highlight else "#888888", lw=1.8 if f in highlight else 0.5))
            ax.text(x + 0.46, yy + 0.46, "–" if st == "absent" else str(f), ha="center", va="center", fontsize=7.5,
                    color="#555555" if st != "present" else "#111111")


def radiograph(fig, it, label_of_token, diff_tokens):
    ax = fig.add_axes((0.03, 0.36, 0.94, 0.56))
    with Image.open(it["_root"] / it["image"]["file_name"]) as im:
        im = im.convert("L")
        scale = 1250 / max(im.size)
        im = im.resize((int(im.width * scale), int(im.height * scale)))
        ax.imshow(im, cmap="gray")
    for k, s in enumerate(it["structures"]):
        x, y, bw, bh = [v * scale for v in s["bbox"]]
        d = k in diff_tokens
        ax.add_patch(Rectangle((x, y), bw, bh, fill=False, ec="#E53935" if d else "#4FC3F7", lw=1.2 if d else 0.6))
        lab = label_of_token(k)
        if lab:
            upper = (y + bh / 2) < im.height / 2
            ax.text(x + bw / 2, y + (bh * 0.15 if upper else bh * 0.85), lab, ha="center", va="center", fontsize=7,
                    color="#FF5252" if d else "white", fontweight="bold" if d else "normal",
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])
    ax.text(0.005, 0.99, "R", transform=ax.transAxes, color="white", fontsize=12, fontweight="bold", va="top",
            path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])
    ax.set_xticks([]); ax.set_yticks([])



rng = random.Random(SEED)
flagged, control = [], []
for name in ("test265", "doctor100", "aku250"):
    rows = lib.rows(name)
    clean = []
    for r in rows:
        it = dict(r["item"]); it["_root"] = ROOTS[name]; it["_set"] = name
        st = [s for s in it["structures"] if s["label"] in STRUCTURE_TO_OCCUPANCY and s.get("fdi") in FDI]
        nums = [s["fdi"] for s in st]
        dup = sorted({f for f in nums if nums.count(f) > 1})
        it["_dup"] = dup
        if dup:
            flagged.append(it)
        elif all(int(v) >= 0 for v in it["targets"]["pointer"]):
            clean.append(it)
    control += rng.sample(sorted(clean, key=lambda x: x["image"]["id"]), 10)
cases = [("R", c) for c in flagged] + [("C", c) for c in control]
rng.shuffle(cases)
print(f"flagged {len(flagged)} control {len(control)}", flush=True)
OUT.mkdir(parents=True, exist_ok=True); (OUT / "key_DO_NOT_SEND").mkdir(exist_ok=True)
forms = [open(OUT / f"reference_audit_form_reviewer{k}.csv", "w", newline="", encoding="utf-8") for k in (1, 2)]
ws = [csv.writer(f) for f in forms]
for w in ws:
    w.writerow(["case", "set", "image_id", "quadrant", "verdict (correct / wrong / cannot tell)", "correct numbering if wrong (e.g. 17->16, 16->15; missing 14)", "comment"])
key = csv.writer(open(OUT / "key_DO_NOT_SEND" / "reference_audit_key.csv", "w", newline="", encoding="utf-8"))
key.writerow(["case", "set", "image_id", "part", "duplicate_numbers"])
with PdfPages(OUT / "reference_audit.pdf") as pdf:
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.06, 0.88, "Reference numbering audit", fontsize=20, fontweight="bold")
    fig.text(0.06, 0.81, "\n".join([
        f"{len(cases)} radiographs from the three test sets, in random order. Each page shows the published reference numbering only.",
        "Please check every quadrant against the radiograph and tick one:  Correct  |  Wrong  |  Cannot tell.",
        "If Wrong, write the correct numbers on the chart or in the form (e.g. '17->16, 16->15; 14 missing').",
        "Judge tooth numbering and which positions are missing. Implants, pontics and roots: note them in the comment.",
        "",
        "Two reviewers work independently, each with their own form (reviewer 1 / reviewer 2), without discussing cases.",
        "Disagreements are resolved afterwards in a joint consensus session.",
        "No model output is shown anywhere in this booklet.",
    ]), fontsize=11, va="top", linespacing=1.6)
    pdf.savefig(fig); plt.close(fig)
    for n, (part, it) in enumerate(cases, 1):
        img = it["image"]; ptr = it["targets"]["pointer"]
        st_all = it["structures"]
        ref_of_token = {k: s["fdi"] for k, s in enumerate(st_all) if s["label"] in STRUCTURE_TO_OCCUPANCY and s.get("fdi") in FDI}
        present = set(ref_of_token.values())
        chart = {f: ("present" if f in present else "absent") for f in FDI}
        fig = plt.figure(figsize=(11.69, 8.27))
        radiograph(fig, it, lambda k: (str(ref_of_token[k]) if k in ref_of_token else None), set())
        fig.text(0.03, 0.955, f"Case {n:03d} · {SETNAME[it['_set']]} · image {img['id']}", fontsize=12, fontweight="bold")
        cx = fig.add_axes((0.10, 0.07, 0.50, 0.26)); cx.set_xlim(-0.2, 16.6); cx.set_ylim(-2.4, 2.2); cx.axis("off")
        draw_chart(cx, 0.1, "Reference", chart, set())
        fig.text(0.64, 0.31, "For each quadrant, is the reference right?", fontsize=11, fontweight="bold")
        y = 0.275
        for q in (1, 2, 3, 4):
            fig.text(0.64, y, QNAME[q], fontsize=10, fontweight="bold")
            fig.text(0.66, y - 0.029, "☐ Correct   ☐ Wrong   ☐ Cannot tell", fontsize=10, fontfamily="DejaVu Sans")
            y -= 0.063
        fig.text(0.64, 0.008, "Corrections / comment: ______________________", fontsize=10)
        pdf.savefig(fig); plt.close(fig)
        for q in (1, 2, 3, 4):
            for w in ws:
                w.writerow([f"{n:03d}", SETNAME[it["_set"]], img["id"], QNAME[q], "", "", ""])
        key.writerow([f"{n:03d}", it["_set"], img["id"], part, " ".join(map(str, it["_dup"]))])
for f in forms: f.close()
print("wrote", OUT)
