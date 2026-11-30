"""(post-hoc, third review round) (1) Risk control on YOLO26m's own confidences vs the alignment, end to end, on the same
131/131 risk-control split; (2) expected wrong entries per chart. YOLO26m score of a filled position: its detection score;
of a position charted absent: (a) 1 - the highest score of any YOLO26m detection of that number (>=0.05, after NMS), or
(b) 0, i.e. absences are never filled automatically. Alignment scores: composite confidence from exact marginals
(ana/e2e_marginals.py)."""
import copy
import sys, json, pickle; sys.path.insert(0, "ana"); sys.path.insert(0, ".")
import numpy as np, lib
sys.path.insert(0, str(lib.REPO / "scripts"))
import evaluate_detector_charts as E
from risk_revision_lib import arr, metrics
from opg_radchart.calibration.risk_control import slot_loss_matrix, fdr_loss_matrix, chart_event_loss_matrix, conformal_risk_control, learn_then_test
U = "/mnt/user-data/uploads/Dental_Charting"; T = np.linspace(0, 1, 501)
gapd = json.loads((lib.REPO / "outputs/slot_chart/predictions_gap_risk_control_v0.1.1.json").read_text())
part = {im["image_id"]: im["partition"] for im in gapd["images"]}
def yolo_absent_scores(scored, name, rule="a"):
    D = E.load_detections(f"{U}/outputs/detector_charts/fdi_yolo26/{name}.json")
    for img in scored:
        dets = E.nms([d for d in D[int(img["image_id"])] if d["score"] >= 0.05])
        best = {}
        for d in dets:
            c = int(str(d["label"]).replace("fdi_", "")); best[c] = max(best.get(c, 0.0), d["score"])
        for s in img["slots"]:
            if s["occupancy"] == "absent": s["score"] = 1.0 - best.get(s["fdi"], 0.0) if rule == "a" else 0.0
    return scored
def absent_zero(scored):
    sc = copy.deepcopy(scored)
    for im in sc:
        for x in im["slots"]:
            if x["occupancy"] == "absent": x["score"] = 0.0
    return sc
SETS = {"test265": "test265", "doctor100": "doctor100", "karachi248": "karachi248"}
E2E = {}; MG = pickle.load(open("ana/e2e_marginals.pkl", "rb"))
for name in SETS:
    d = pickle.load(open(f"ana/yolo_evidence_scored_{name}.pkl", "rb"))
    new, gap, yolo = d["e2e"]
    for a, b in ((gap, MG[name]["alignment C"]), (new, MG[name]["C + YOLO26m evidence"])):
        assert [[x["correct"] for x in i["slots"]] for i in a] == [[x["correct"] for x in i["slots"]] for i in b]
    E2E[name] = {"alignment C": MG[name]["alignment C"], "C + YOLO26m evidence": MG[name]["C + YOLO26m evidence"],
                 "alignment C (b)": absent_zero(MG[name]["alignment C"]),
                 "YOLO26m (a)": yolo_absent_scores(copy.deepcopy(yolo), name, "a"), "YOLO26m (b)": yolo_absent_scores(copy.deepcopy(yolo), name, "b")}
out = {"protocol": __doc__, "risk": {}, "edits": {}}
TARGETS = [("crc_position", 0.02), ("crc_position", 0.05), ("ltt_fdp", 0.05), ("crc_chart_any_error", 0.05), ("crc_chart_any_error", 0.10)]
for m in ("alignment C", "alignment C (b)", "YOLO26m (a)", "YOLO26m (b)", "C + YOLO26m evidence"):
    pool = E2E["test265"][m]
    cal = [s for s in pool if part.get(s["image_id"]) == "calibration"]; te = [s for s in pool if part.get(s["image_id"]) == "test"]
    Sc, Cc, Vc, _ = arr([{**s, "group": "x"} for s in cal])
    sets = {"internal test half": te, "dentist": E2E["doctor100"][m], "karachi": E2E["karachi248"][m]}
    out["risk"][m] = {}
    for meth, a in TARGETS:
        L = {"crc_position": slot_loss_matrix, "ltt_fdp": fdr_loss_matrix, "crc_chart_any_error": chart_event_loss_matrix}[meth](Sc, Cc, Vc, T)[0]
        f = learn_then_test(L, T, a, delta=0.1) if meth == "ltt_fdp" else conformal_risk_control(L, T, a)
        th = f["threshold"]; th = np.inf if th is None or not np.isfinite(th) else th
        row = {"threshold": None if not np.isfinite(th) else float(th)}
        for k, v in sets.items():
            S, C, V, _ = arr([{**s, "group": "x"} for s in v]); row[k] = metrics(S, C, V, th)
        out["risk"][m][f"{meth}@{a}"] = row
        print(m, f"{meth}@{a}", "th", row["threshold"], " | ".join(f"{k}: err {r['error_per_assessable_position']:.4f} any {r['charts_with_any_filled_error']:.3f} cov {r['coverage']:.3f}" for k, r in row.items() if k != "threshold"), flush=True)
    # AUROC of correct vs wrong on the internal test half
    from sklearn.metrics import roc_auc_score
    s_ = [x["score"] for im in te for x in im["slots"] if x["assessable"]]; c_ = [x["correct"] for im in te for x in im["slots"] if x["assessable"]]
    out["risk"][m]["auroc_internal_half"] = float(roc_auc_score(c_, s_)); print(m, "AUROC", round(out["risk"][m]["auroc_internal_half"], 3))
# expected wrong entries per chart (all evaluable images and fully referenced only)
SC = pickle.load(open("ana/scored_all.pkl", "rb"))
def edits(imgs):
    w = [sum((not s["correct"]) for s in im["slots"] if s["assessable"]) for im in imgs]
    full = [x for im, x in zip(imgs, w) if sum(s["assessable"] for s in im["slots"]) == 32]
    return {"mean_all": float(np.mean(w)), "mean_fully_referenced": float(np.mean(full)), "n_all": len(w), "n_full": len(full)}
for name, key in (("test265", "test265"), ("doctor100", "doctor100"), ("karachi248", "aku250")):
    out["edits"][name] = {f"e2e {m}": edits(v) for m, v in E2E[name].items()}
    for m in ("gap", "fused"):
        if m in SC[key]: out["edits"][name][f"reference boxes {m}"] = edits(SC[key][m])
    print(name, {k: round(v["mean_fully_referenced"], 2) for k, v in out["edits"][name].items()}, flush=True)
pooled = {}
for k in out["edits"]["test265"]:
    n = sum(out["edits"][s][k]["n_full"] for s in out["edits"]); pooled[k] = sum(out["edits"][s][k]["mean_fully_referenced"] * out["edits"][s][k]["n_full"] for s in out["edits"]) / n
out["edits"]["pooled_fully_referenced"] = pooled; print("pooled", {k: round(v, 2) for k, v in pooled.items()})
json.dump(out, open("ana/yolo_risk_edits.json", "w"), indent=1)
