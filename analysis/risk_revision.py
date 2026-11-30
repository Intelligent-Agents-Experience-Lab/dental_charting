"""R2/R6/R8: the three error quantities, LTT and chart-level CRC, unseen sites, per-source curves, calibration metrics."""
import sys, json, pickle; sys.path.insert(0, "ana")
from pathlib import Path
import numpy as np
import lib
from opg_radchart.calibration.risk_control import (slot_loss_matrix, fdr_loss_matrix, chart_event_loss_matrix,
                                                   conformal_risk_control, learn_then_test)
T = np.linspace(0, 1, 501)
REPO = lib.REPO
def arr(images):
    S = np.array([[s.get("score", 0.0) for s in im["slots"]] for im in images], float)
    C = np.array([[s["correct"] for s in im["slots"]] for im in images], bool)
    V = np.array([[s["assessable"] for s in im["slots"]] for im in images], bool)
    G = np.array([im["group"] for im in images])
    return S, C, V, G
def metrics(S, C, V, th):
    auto = (S >= th) & V
    wrong = auto & ~C
    n_auto, n_wrong, n_v = auto.sum(1), wrong.sum(1), V.sum(1)
    return {"threshold": float(th), "n_images": int(len(S)),
            "error_per_assessable_position": float((n_wrong / np.maximum(n_v, 1)).mean()),        # what CRC bounds
            "error_among_filled_pooled": float(n_wrong.sum() / max(n_auto.sum(), 1)),
            "error_among_filled_image_mean": float(np.where(n_auto > 0, n_wrong / np.maximum(n_auto, 1), 0).mean()),  # what LTT bounds
            "charts_with_any_filled_error": float((n_wrong > 0).mean()),                         # chart-level CRC bounds this
            "coverage": float((n_auto / np.maximum(n_v, 1)).mean()),
            "charts_with_no_fill": float((n_auto == 0).mean())}
gapd = json.loads((REPO / "outputs/slot_chart/predictions_gap_risk_control_v0.1.1.json").read_text())
slotd = json.loads((REPO / "outputs/slot_chart/predictions_risk_control_v0.1.1.json").read_text())
SC = pickle.load(open("ana/scored_all.pkl", "rb"))
out = {"definitions": {
    "error_per_assessable_position": "wrong auto-filled positions / assessable positions, averaged over images (CRC loss, Eq. 5)",
    "error_among_filled_image_mean": "wrong auto-filled / auto-filled positions per image (0 if none), averaged (LTT loss)",
    "error_among_filled_pooled": "all wrong auto-filled / all auto-filled positions",
    "charts_with_any_filled_error": "share of radiographs with at least one wrong auto-filled position (chart-level CRC loss)"}}
for name, d in (("gap", gapd), ("slot", slotd)):
    cal = [im for im in d["images"] if im["partition"] == "calibration"]
    te = [im for im in d["images"] if im["partition"] != "calibration"]
    Sc, Cc, Vc, Gc = arr(cal); St, Ct, Vt, Gt = arr(te)
    Lpos, _ = slot_loss_matrix(Sc, Cc, Vc, T); Lfdp, _ = fdr_loss_matrix(Sc, Cc, Vc, T); Lchart, _ = chart_event_loss_matrix(Sc, Cc, Vc, T)
    ext = {}
    if name == "gap":
        ext = {"dentist100 (unseen site)": arr(SC["doctor100"]["gap"]), "karachi248 (unseen site)": arr(SC["aku250"]["gap"])}
    else:
        ext = {"dentist100 (unseen site)": arr(SC["doctor100"]["slot"]), "karachi248 (unseen site)": arr(SC["aku250"]["slot"])}
    res = {}
    for a in (0.01, 0.02, 0.05, 0.10):
        for method, fit in (("crc_position", lambda: conformal_risk_control(Lpos, T, a)),
                            ("ltt_fdp", lambda: learn_then_test(Lfdp, T, a, delta=0.1)),
                            ("crc_chart_any_error", lambda: conformal_risk_control(Lchart, T, a))):
            f = fit(); th = f["threshold"]
            th = np.inf if th is None or not np.isfinite(th) else th
            e = {"risk_test (internal sources)": metrics(St, Ct, Vt, th)}
            e["risk_test by source"] = {g: metrics(St[Gt == g], Ct[Gt == g], Vt[Gt == g], th) for g in sorted(set(Gt))}
            for k, (S2, C2, V2, _) in ext.items():
                e[k] = metrics(S2, C2, V2, th)
            res[f"{method}@{a}"] = e
    # per-source risk-coverage curves on the risk test half
    curves = {}
    for g in ["all"] + sorted(set(Gt)):
        m = np.ones(len(St), bool) if g == "all" else Gt == g
        rows = [metrics(St[m], Ct[m], Vt[m], th) for th in T[::5]]
        curves[g] = [(r["threshold"], r["coverage"], r["error_among_filled_pooled"], r["error_per_assessable_position"]) for r in rows]
    for k, (S2, C2, V2, _) in ext.items():
        rows = [metrics(S2, C2, V2, th) for th in T[::5]]
        curves[k] = [(r["threshold"], r["coverage"], r["error_among_filled_pooled"], r["error_per_assessable_position"]) for r in rows]
    out[name] = {"results": res, "curves": curves}
    for k in ("crc_position@0.02", "ltt_fdp@0.05", "crc_chart_any_error@0.1"):
        e = res[k]; r = e["risk_test (internal sources)"]
        print(name, k, f"th={r['threshold']:.3f} pos={r['error_per_assessable_position']:.4f} fdp={r['error_among_filled_pooled']:.4f} anychart={r['charts_with_any_filled_error']:.3f} cov={r['coverage']:.3f} nofill={r['charts_with_no_fill']:.3f}",
              "| dentist", {kk: round(v, 4) for kk, v in e["dentist100 (unseen site)"].items() if kk in ("error_per_assessable_position", "error_among_filled_pooled", "coverage", "charts_with_any_filled_error")},
              "| karachi", {kk: round(v, 4) for kk, v in e["karachi248 (unseen site)"].items() if kk in ("error_per_assessable_position", "error_among_filled_pooled", "coverage", "charts_with_any_filled_error")})
# calibration of scores: ECE (15 equal-width bins), Brier, AUROC for correctness, on assessable positions
from sklearn.metrics import roc_auc_score
def calib(images):
    s = np.array([x.get("score", 0.0) for im in images for x in im["slots"] if x["assessable"]]); c = np.array([x["correct"] for im in images for x in im["slots"] if x["assessable"]], float)
    bins = np.clip((s * 15).astype(int), 0, 14); ece = 0.0; rel = []
    for b in range(15):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(s[m].mean() - c[m].mean()); rel.append((b, int(m.sum()), float(s[m].mean()), float(c[m].mean())))
    return {"n": int(len(s)), "ece": float(ece), "brier": float(((s - c) ** 2).mean()), "auroc": float(roc_auc_score(c, s)) if 0 < c.mean() < 1 else None,
            "share_ge_0999": float((s >= 0.999).mean()), "reliability": rel}
cal_out = {}
for setname, getter in (("risk_test", lambda m: [im for im in (gapd if m == "gap" else slotd)["images"] if im["partition"] != "calibration"]),
                        ("test265", lambda m: SC["test265"][m]), ("dentist100", lambda m: SC["doctor100"][m]), ("karachi248", lambda m: SC["aku250"][m])):
    for m in ("slot", "fused", "gap"):
        if setname == "risk_test" and m == "fused": continue
        cal_out[f"{setname}/{m}"] = calib(getter(m))
        c = cal_out[f"{setname}/{m}"]; print("calib", setname, m, f"ECE={c['ece']:.4f} Brier={c['brier']:.4f} AUROC={c['auroc']:.3f} >=.999 {c['share_ge_0999']:.2f}")
out["calibration"] = cal_out
json.dump(out, open("ana/risk_revision.json", "w"), indent=1)
