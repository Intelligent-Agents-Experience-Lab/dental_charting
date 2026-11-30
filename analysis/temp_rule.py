"""Reviewer M1 control: hand-tuned spacing rule with one temperature T fitted on validation by CRF likelihood.
P_T(a|x) ∝ exp(S_rule(a)/T): every energy weight divided by T, widths unchanged (best chart unchanged).
Then the same risk-control split, losses and thresholds as heuristic_risk.py."""
import sys, json; sys.path.insert(0, "ana"); sys.path.insert(0, ".")
import numpy as np, torch, lib
from risk_revision_lib import arr, metrics
from opg_radchart.calibration.risk_control import slot_loss_matrix, fdr_loss_matrix, chart_event_loss_matrix, conformal_risk_control, learn_then_test
from sklearn.metrics import roc_auc_score
ga = lib.ga; T = np.linspace(0, 1, 501)
best = json.load(open("ana/heuristic_gap_extended2.json"))["chosen"]
R = ga.init_params(w_gap=best[0]); R["w_ins"] = torch.tensor(float(best[1]), dtype=torch.float64)
for k in ("c_inc", "c_can", "c_pre", "c_mol"): R[k] = torch.tensor(1.0, dtype=torch.float64)
ENERGY = ["w_ptr", "w_fdi", "w_occ", "w_abs", "w_ins", "w_gap", "w_end"]
def scaled(t): return {k: (v / t if k in ENERGY else v) for k, v in R.items()}
batch = ga.prepare_batch(ga.prepare(lib.rows("validation")))
grid = np.exp(np.linspace(np.log(0.5), np.log(200), 121))
with torch.no_grad():
    nlls = [float(ga.nll_batch(batch, scaled(t), l2=0.0)) for t in grid]
k = int(np.argmin(nlls)); tbest = float(grid[k])
lo, hi = grid[max(k-1, 0)], grid[min(k+1, len(grid)-1)]
for _ in range(40):                                   # golden-section refinement
    a, b = lo + 0.382*(hi-lo), lo + 0.618*(hi-lo)
    with torch.no_grad():
        fa, fb = float(ga.nll_batch(batch, scaled(a), l2=0.0)), float(ga.nll_batch(batch, scaled(b), l2=0.0))
    if fa < fb: hi = b
    else: lo = a
tbest = (lo + hi) / 2
with torch.no_grad():
    print("validation NLL: T=1", round(float(ga.nll_batch(batch, scaled(1.0), l2=0.0)), 3), "best T", round(tbest, 3),
          round(float(ga.nll_batch(batch, scaled(tbest), l2=0.0)), 3), "learned C", round(float(ga.nll_batch(batch, lib.P, l2=0.0)), 3), flush=True)
gapd = json.loads((lib.REPO / "outputs/slot_chart/predictions_gap_risk_control_v0.1.1.json").read_text())
part = {im["image_id"]: im["partition"] for im in gapd["images"]}
out = {"T": tbest}
for label, PP in (("C", lib.P), ("hand-tuned rule", R), ("hand-tuned rule, tempered", scaled(tbest))):
    pool = [lib.scored(r, ga.decode(r, PP)) for r in lib.rows("test265") if r["item"]["image"]["id"] in part]
    cal = [{**s, "group": "x"} for s in pool if part[s["image_id"]] == "calibration"]; te = [{**s, "group": "x"} for s in pool if part[s["image_id"]] == "test"]
    ext = {"dentist": [{**lib.scored(r, ga.decode(r, PP)), "group": "x"} for r in lib.rows("doctor100")],
           "karachi": [{**lib.scored(r, ga.decode(r, PP)), "group": "x"} for r in lib.rows("aku250")]}
    Sc, Cc, Vc, _ = arr(cal); o = out[label] = {}
    s_ = np.array([x["score"] for im in te for x in im["slots"] if x["assessable"]]); c_ = np.array([x["correct"] for im in te for x in im["slots"] if x["assessable"]], bool)
    o["auroc"] = float(roc_auc_score(c_, s_)); o["share_ge_0.999"] = float(np.mean(s_ >= 0.999)); o["wrong_share_ge_0.999"] = float(np.mean(s_[~c_] >= 0.999))
    o["slot_acc_internal_half"] = float(c_.mean())
    for meth, a in (("crc_position", 0.01), ("crc_position", 0.02), ("crc_position", 0.05), ("ltt_fdp", 0.05), ("crc_chart_any_error", 0.05), ("crc_chart_any_error", 0.10)):
        L = {"crc_position": slot_loss_matrix, "ltt_fdp": fdr_loss_matrix, "crc_chart_any_error": chart_event_loss_matrix}[meth](Sc, Cc, Vc, T)[0]
        f = learn_then_test(L, T, a, delta=0.1) if meth == "ltt_fdp" else conformal_risk_control(L, T, a)
        th = f["threshold"]; th = np.inf if th is None or not np.isfinite(th) else th
        row = {"threshold": float(th) if np.isfinite(th) else None, "internal half": metrics(*arr(te)[:3], th), **{k: metrics(*arr(v)[:3], th) for k, v in ext.items()}}
        o[f"{meth}@{a}"] = row
        print(label, f"{meth}@{a}", "thr", row["threshold"], " | ".join(f"{k}: err {r['error_per_assessable_position']:.4f} any {r['charts_with_any_filled_error']:.3f} cov {r['coverage']:.3f}" for k, r in row.items() if k != "threshold"), flush=True)
    print(label, "AUROC", round(o["auroc"], 3), ">=0.999", round(o["share_ge_0.999"], 3), "wrong>=0.999", round(o["wrong_share_ge_0.999"], 3), flush=True)
json.dump(out, open("ana/temp_rule.json", "w"), indent=1)
