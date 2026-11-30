"""Shared helpers for the MedIA-revision analyses (reference boxes, frozen models, cached model outputs)."""
import sys, pickle, json
from pathlib import Path
import numpy as np, torch
W = Path(__file__).resolve().parents[1]
REPO = W / "repo"
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "src"))
import train_slot_chart as v2
from opg_radchart.models.anatomy_decoder import slot_chart_v3 as s3
from opg_radchart.models.anatomy_decoder import gap_alignment as ga
from opg_radchart.models.anatomy_decoder.learned import decode_learned_fdi
from opg_radchart.evaluation.chart_metrics import chart_summary, ordering_violations
from opg_radchart.models.anatomy_decoder.rule_based import FDI_SLOTS

FROZEN = torch.load(W / "gap_alignment_params.pt", weights_only=False)
ga.FLOOR = FROZEN["floor"]
P = FROZEN["params"]
_fdi_state = torch.load("/mnt/user-data/uploads/Dental_Charting/outputs/checkpoints/anatomy/contextual_fdi_v1_heldout/latest.pt",
                        map_location="cpu", weights_only=False)
FDI_DECODER = _fdi_state["config"].get("decoder", {})
SETS = {"test265": "fusion_test265.pkl", "doctor100": "fusion_doctor100.pkl", "aku250": "fusion_aku250.pkl",
        "validation": "fusion_validation.pkl"}

def rows(name):
    return pickle.load(open(W / SETS[name], "rb"))

def fused_records(row, beta=1.5, penalty=8.0):
    lp = row["log_ptr"].clone().double()
    if beta and row["log_fdi"].shape[0]:
        lp[:, 1:] = lp[:, 1:] + beta * row["log_fdi"].double().T
    return s3.decode_slot_chart_v3(lp, row["log_occ"], s3.assignable_mask(row["item"]["structures"]), penalty)

def classifier_records(row):
    st = row["item"]["structures"]
    probs = row["log_fdi"].exp().tolist() if len(st) else []
    dets = [{"index": k, "label": s["label"], "centroid": [s["bbox"][0] + s["bbox"][2] / 2, s["bbox"][1] + s["bbox"][3] / 2],
             "fdi_probabilities": q} for k, (s, q) in enumerate(zip(st, probs))]
    assignments, _ = decode_learned_fdi(dets, **FDI_DECODER)
    return v2._baseline_records(assignments, st, "fdi_confidence")

def scored(row, records):
    it = row["item"]; xs = v2._centroids(it["structures"])
    return {**v2.image_metadata(it["image"]), "slots": v2.score_records(records, it),
            "ordering": ordering_violations({r["fdi"]: xs[r["token"]] for r in records if r["token"] is not None})}

def decode_all(row, params=None, methods=("geometry", "classifier", "slot", "fused", "gap")):
    out = {}
    for m in methods:
        if m == "geometry":
            out[m] = v2.score_geometry_baseline([row["item"]])[0]; continue
        rec = {"classifier": classifier_records, "slot": lambda r: s3.decode_slot_chart_v3(r["log_ptr"], r["log_occ"]),
               "fused": fused_records, "gap": lambda r: ga.decode(r, params or P)}[m](row)
        out[m] = scored(row, rec)
    return out

def point(imgs):
    n_ok = n_as = comp = allok = 0
    for img in imgs:
        a = [s for s in img["slots"] if s["assessable"]]
        n_as += len(a); n_ok += sum(s["correct"] for s in a)
        if len(a) == 32:
            comp += 1; allok += all(s["correct"] for s in a)
    return {"slot_accuracy": n_ok / max(n_as, 1), "all_correct": allok / max(comp, 1), "n_images": len(imgs),
            "n_complete": comp, "n_slots": n_as}

def summary(imgs, resamples=2000):
    s = chart_summary(imgs, resamples)
    keys = ("slot_accuracy", "all_slots_correct_image_rate", "false_absent_per_image", "false_present_per_image",
            "wrong_number_or_state_per_image", "ordering_violation_image_rate")
    return {k: {m: round(float(s[k][m]), 4) for m in ("estimate", "ci_low", "ci_high")} for k in keys if k in s}
