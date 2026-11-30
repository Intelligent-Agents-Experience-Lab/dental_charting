"""Choose (beta, unused penalty) on VALIDATION only; then apply that single setting once to the test sets.

Fused cost for slot j taking structure k:
    -[ log p_slot(pointer = k | j) + max_occ log p(occ) + beta * log p_FDI-head(class = j | structure k) ]
beta = 0 is the v2 slot model; the FDI head adds tooth-shape evidence (molar vs premolar, etc.).
"""
import sys, json, pickle, itertools
from pathlib import Path
import torch
W = Path(sys.argv[1]); REPO = Path(sys.argv[2])
sys.path.insert(0, str(REPO/"scripts")); sys.path.insert(0, str(REPO/"src"))
import train_slot_chart as v2
from opg_radchart.models.anatomy_decoder import slot_chart_v3 as s3
from opg_radchart.evaluation.chart_metrics import chart_summary, ordering_violations

def decode(row, beta, penalty):
    lp = row["log_ptr"].clone().double()
    if beta and row["log_fdi"].shape[0]:
        lp[:, 1:] = lp[:, 1:] + beta * row["log_fdi"].double().T       # [32, N]
    return s3.decode_slot_chart_v3(lp, row["log_occ"], s3.assignable_mask(row["item"]["structures"]), penalty)

def score(rows, beta, penalty):
    out = []
    for r in rows:
        recs = decode(r, beta, penalty)
        it = r["item"]
        xs = v2._centroids(it["structures"])
        out.append({**v2.image_metadata(it["image"]), "slots": v2.score_records(recs, it),
                    "ordering": ordering_violations({x["fdi"]: xs[x["token"]] for x in recs if x["token"] is not None})})
    return out

def acc(scored):
    a = [s for img in scored for s in img["slots"] if s["assessable"]]
    imgs = [img for img in scored if any(s["assessable"] for s in img["slots"])]
    return sum(s["correct"] for s in a) / len(a), sum(all(s["correct"] for s in img["slots"] if s["assessable"]) for img in imgs) / len(imgs)

val = pickle.load(open(W/"fusion_validation.pkl", "rb"))
grid = []
for beta, pen in itertools.product([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0], [0.0, 2.0, 8.0]):
    a, c = acc(score(val, beta, pen))
    grid.append({"beta": beta, "unused_penalty": pen, "slot_accuracy": a, "all_correct": c})
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in grid[-1].items()}), flush=True)
best = max(grid, key=lambda g: (round(g["slot_accuracy"], 4), g["all_correct"], -g["beta"], -g["unused_penalty"]))
print("CHOSEN ON VALIDATION:", best, flush=True)
result = {"chosen_on": "fdi_head/heldout_v0.1.1/instances_validation.json", "grid": grid, "chosen": best, "test": {}}
for name in ("test265", "doctor100"):
    rows = pickle.load(open(W/f"fusion_{name}.pkl", "rb"))
    for label, b, p in (("v2_slot", 0.0, 0.0), ("fused", best["beta"], best["unused_penalty"])):
        s = score(rows, b, p)
        summ = chart_summary(s, 2000)
        result["test"][f"{name}/{label}"] = {k: summ[k] for k in ("slot_accuracy", "all_slots_correct_image_rate",
              "false_absent_per_image", "false_present_per_image", "wrong_number_or_state_per_image", "ordering_violation_image_rate")}
        o = result["test"][f"{name}/{label}"]
        print(name, label, f"acc={o['slot_accuracy']['estimate']:.4f} [{o['slot_accuracy']['ci_low']:.4f},{o['slot_accuracy']['ci_high']:.4f}]",
              f"all={o['all_slots_correct_image_rate']['estimate']:.3f}", f"FA={o['false_absent_per_image']['estimate']:.2f}",
              f"FP={o['false_present_per_image']['estimate']:.2f}", f"wrong#={o['wrong_number_or_state_per_image']['estimate']:.2f}",
              f"order={o['ordering_violation_image_rate']['estimate']:.3f}", flush=True)
(W/"fusion_results.json").write_text(json.dumps(result, indent=2, default=float))
