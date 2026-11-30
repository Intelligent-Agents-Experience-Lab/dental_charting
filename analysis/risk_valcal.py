"""Sensitivity (added after review): risk-control thresholds fitted on cross-fitted VALIDATION scores of the gap-aware
alignment C (5 folds by leakage group, same fitting as the ablations), so no internal test image is used for calibration.
The frozen thresholds are then applied to all 265 internal test radiographs and the two external sets (frozen model C)."""
import sys, json, pickle; sys.path.insert(0, "ana")
import numpy as np, lib
from ablations import fit, folds
from risk_revision_lib import arr, metrics
from opg_radchart.calibration.risk_control import slot_loss_matrix, fdr_loss_matrix, chart_event_loss_matrix, conformal_risk_control, learn_then_test
ga = lib.ga; T = np.linspace(0, 1, 501)
val = lib.rows("validation"); f = folds(val); recs = [None] * len(val)
for k in range(5):
    Pk = fit("C_full", [r for r, g in zip(val, f) if g != k])
    for n, (r, g) in enumerate(zip(val, f)):
        if g == k: recs[n] = {**lib.scored(r, ga.decode(r, Pk)), "group": "x"}
    print("fold", k, flush=True)
pickle.dump(recs, open("ana/risk_valcal_crossfit.pkl", "wb"))
cal = [r for r in recs if any(s["assessable"] for s in r["slots"])]
SC = pickle.load(open("ana/scored_all.pkl", "rb"))
tests = {"internal (all 265)": SC["test265"]["gap"], "dentist": SC["doctor100"]["gap"], "karachi": SC["aku250"]["gap"]}
gapd = json.loads((lib.REPO / "outputs/slot_chart/predictions_gap_risk_control_v0.1.1.json").read_text())
half = {im["image_id"] for im in gapd["images"] if im["partition"] != "calibration"}
tests["internal (original test half)"] = [im for im in SC["test265"]["gap"] if im["image_id"] in half]
Sc, Cc, Vc, _ = arr(cal)
out = {"n_calibration_images": len(cal), "n_assessable_calibration_slots": int(Vc.sum()), "results": {}}
print("calibration images", len(cal), "assessable slots", int(Vc.sum()), "slot error all filled", round(float(((~Cc) & Vc).sum() / Vc.sum()), 4))
for meth, a in (("crc_position", 0.01), ("crc_position", 0.02), ("crc_position", 0.05), ("ltt_fdp", 0.05), ("crc_chart_any_error", 0.05), ("crc_chart_any_error", 0.10)):
    L = {"crc_position": slot_loss_matrix, "ltt_fdp": fdr_loss_matrix, "crc_chart_any_error": chart_event_loss_matrix}[meth](Sc, Cc, Vc, T)[0]
    fr = learn_then_test(L, T, a, delta=0.1) if meth == "ltt_fdp" else conformal_risk_control(L, T, a)
    th = fr["threshold"]; th = np.inf if th is None or not np.isfinite(th) else th
    row = {"threshold": float(th) if np.isfinite(th) else None}
    for k, v in tests.items(): row[k] = metrics(*arr([{**im, "group": "x"} for im in v])[:3], th)
    out["results"][f"{meth}@{a}"] = row
    print(f"{meth}@{a} thr {row['threshold']}", " | ".join(f"{k}: err {r['error_per_assessable_position']:.4f} fdp {r['error_among_filled_image_mean']:.4f} any {r['charts_with_any_filled_error']:.3f} cov {r['coverage']:.3f}" for k, r in row.items() if k != "threshold"), flush=True)
json.dump(out, open("ana/risk_valcal.json", "w"), indent=1)
