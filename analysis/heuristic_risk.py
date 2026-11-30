"""Risk control with the hand-tuned spacing rule's composite scores (reference boxes, same 131/131 split) vs C."""
import sys, json; sys.path.insert(0, "ana"); sys.path.insert(0, ".")
import numpy as np, torch, lib
from risk_revision_lib import arr, metrics
from opg_radchart.calibration.risk_control import slot_loss_matrix, fdr_loss_matrix, chart_event_loss_matrix, conformal_risk_control, learn_then_test
from sklearn.metrics import roc_auc_score
ga = lib.ga; T = np.linspace(0, 1, 501)
best = json.load(open("ana/heuristic_gap_extended2.json"))["chosen"]
P = ga.init_params(w_gap=best[0]); P["w_ins"] = torch.tensor(float(best[1]), dtype=torch.float64)
for k in ("c_inc", "c_can", "c_pre", "c_mol"): P[k] = torch.tensor(1.0, dtype=torch.float64)
gapd = json.loads((lib.REPO / "outputs/slot_chart/predictions_gap_risk_control_v0.1.1.json").read_text())
part = {im["image_id"]: im["partition"] for im in gapd["images"]}
out = {}
for label, PP in (("C", lib.P), ("hand-tuned rule", P)):
    pool = [lib.scored(r, ga.decode(r, PP)) for r in lib.rows("test265") if r["item"]["image"]["id"] in part]
    cal = [{**s, "group": "x"} for s in pool if part[s["image_id"]] == "calibration"]; te = [{**s, "group": "x"} for s in pool if part[s["image_id"]] == "test"]
    ext = {"dentist": [{**lib.scored(r, ga.decode(r, PP)), "group": "x"} for r in lib.rows("doctor100")],
           "karachi": [{**lib.scored(r, ga.decode(r, PP)), "group": "x"} for r in lib.rows("aku250")]}
    Sc, Cc, Vc, _ = arr(cal); out[label] = {}
    s_ = [x["score"] for im in te for x in im["slots"] if x["assessable"]]; c_ = [x["correct"] for im in te for x in im["slots"] if x["assessable"]]
    out[label]["auroc"] = float(roc_auc_score(c_, s_)); out[label]["share_ge_0.999"] = float(np.mean(np.array(s_) >= 0.999))
    out[label]["wrong_share_ge_0.999"] = float(np.mean(np.array(s_)[~np.array(c_, bool)] >= 0.999))
    for meth, a in (("crc_position", 0.01), ("crc_position", 0.02), ("crc_position", 0.05), ("ltt_fdp", 0.05), ("crc_chart_any_error", 0.05)):
        L = {"crc_position": slot_loss_matrix, "ltt_fdp": fdr_loss_matrix, "crc_chart_any_error": chart_event_loss_matrix}[meth](Sc, Cc, Vc, T)[0]
        f = learn_then_test(L, T, a, delta=0.1) if meth == "ltt_fdp" else conformal_risk_control(L, T, a)
        th = f["threshold"]; th = np.inf if th is None or not np.isfinite(th) else th
        row = {"internal half": metrics(*arr(te)[:3], th), **{k: metrics(*arr(v)[:3], th) for k, v in ext.items()}}
        out[label][f"{meth}@{a}"] = row
        print(label, f"{meth}@{a}", " | ".join(f"{k}: err {r['error_per_assessable_position']:.4f} any {r['charts_with_any_filled_error']:.3f} cov {r['coverage']:.3f}" for k, r in row.items()), flush=True)
    print(label, "AUROC", round(out[label]["auroc"], 3), ">=0.999", round(out[label]["share_ge_0.999"], 3), "wrong>=0.999", round(out[label]["wrong_share_ge_0.999"], 3), flush=True)
json.dump(out, open("ana/heuristic_risk.json", "w"), indent=1)
