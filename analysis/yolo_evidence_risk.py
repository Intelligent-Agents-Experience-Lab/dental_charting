"""Risk control with the YOLO26m-evidence extension (beta from ana/yolo_evidence_selection.json), reference boxes.
Same risk-control split (131 calibration / 131 test, internal), same thresholds grid and procedures as risk_revision.py;
the external sets are unseen sites. A sanity check first reproduces the stored scores of the gap-aware model."""
import sys, json, pickle; sys.path.insert(0, "ana"); sys.path.insert(0, ".")
import numpy as np, torch, lib
from risk_revision_lib import arr, metrics
from opg_radchart.calibration.risk_control import slot_loss_matrix, fdr_loss_matrix, chart_event_loss_matrix, conformal_risk_control, learn_then_test
import yolo_evidence as Y   # reuses log_yolo / yolo_dets / with_yolo (no stage argument -> nothing runs)
T = np.linspace(0, 1, 501)
beta = json.load(open("ana/yolo_evidence_selection.json"))["beta"]
gapd = json.loads((lib.REPO / "outputs/slot_chart/predictions_gap_risk_control_v0.1.1.json").read_text())
part = {im["image_id"]: (im["partition"], im["group"]) for im in gapd["images"]}
def score_rows(name, ydet, b, ids=None):
    out = []
    for r in lib.rows(name):
        iid = r["item"]["image"]["id"]
        if ids is not None and iid not in ids: continue
        L = Y.log_yolo(r["item"]["structures"], ydet.get(int(iid), [])) if b else None
        rr = Y.with_yolo(r, L, b); s = lib.scored(rr, lib.ga.decode(rr, lib.P))
        s["group"] = part.get(iid, ("", name))[1]; s["partition"] = part.get(iid, ("", ""))[0]; out.append(s)
    return out
Yi = Y.yolo_dets("test265")
base = score_rows("test265", Yi, 0, set(part))
ref = {im["image_id"]: im for im in gapd["images"]}
dmax = max(abs(a["score"] - b.get("score", 0.0)) for s in base for a, b in zip(ref[s["image_id"]]["slots"], s["slots"]))
print("sanity: max |stored - recomputed| score =", dmax, flush=True)
res, rc = {}, {}
for label, b in (("gap", 0), ("gap_plus_yolo", beta)):
    pool = score_rows("test265", Yi, b, set(part))
    cal = [s for s in pool if s["partition"] == "calibration"]; te = [s for s in pool if s["partition"] == "test"]
    ext = {"dentist100": score_rows("doctor100", Y.yolo_dets("doctor100"), b), "karachi248": score_rows("aku250", Y.yolo_dets("karachi248"), b)}
    Sc, Cc, Vc, _ = arr(cal); St, Ct, Vt, _ = arr(te)
    L = {"crc_position": slot_loss_matrix(Sc, Cc, Vc, T)[0], "ltt_fdp": fdr_loss_matrix(Sc, Cc, Vc, T)[0], "crc_chart_any_error": chart_event_loss_matrix(Sc, Cc, Vc, T)[0]}
    res[label] = {}
    for a in (0.01, 0.02, 0.05, 0.10):
        for m in L:
            f = learn_then_test(L[m], T, a, delta=0.1) if m == "ltt_fdp" else conformal_risk_control(L[m], T, a)
            th = f["threshold"]; th = np.inf if th is None or not np.isfinite(th) else th
            e = {"internal risk-test half": metrics(St, Ct, Vt, th)}
            for k, v in ext.items(): e[k] = metrics(*arr(v)[:3], th)
            res[label][f"{m}@{a}"] = e
    for k in ("crc_position@0.02", "crc_position@0.05", "ltt_fdp@0.05", "crc_chart_any_error@0.05", "crc_chart_any_error@0.1"):
        e = res[label][k]
        print(label, k, " | ".join(f"{s}: err {v['error_per_assessable_position']:.4f} fdp {v['error_among_filled_pooled']:.4f} any {v['charts_with_any_filled_error']:.3f} cov {v['coverage']:.3f}" for s, v in e.items()), flush=True)
json.dump(res, open("ana/yolo_evidence_risk.json", "w"), indent=1)
