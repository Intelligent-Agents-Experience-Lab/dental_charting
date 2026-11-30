"""Site recalibration: refit the risk-controlled threshold with k images from the new site, evaluate on the rest.
Two schemes: 'site' (k local images only) and 'pooled+site' (internal calibration half + k local images).
Repeated random splits; reports mean realised risk, share of splits above target, coverage."""
import sys, json, pickle; sys.path.insert(0, "ana")
import numpy as np
import lib
from risk_revision_lib import arr, metrics
from opg_radchart.calibration.risk_control import slot_loss_matrix, fdr_loss_matrix, chart_event_loss_matrix, conformal_risk_control, learn_then_test
T = np.linspace(0, 1, 501)
gapd = json.loads((lib.REPO / "outputs/slot_chart/predictions_gap_risk_control_v0.1.1.json").read_text())
SC = pickle.load(open("ana/scored_all.pkl", "rb"))
cal = arr([im for im in gapd["images"] if im["partition"] == "calibration"])
LOSS = {"crc_position": (slot_loss_matrix, "error_per_assessable_position"),
        "ltt_fdp": (fdr_loss_matrix, "error_among_filled_image_mean"),
        "crc_chart_any_error": (chart_event_loss_matrix, "charts_with_any_filled_error")}
def fit(method, S, C, V, a):
    L, _ = LOSS[method][0](S, C, V, T)
    f = learn_then_test(L, T, a, delta=0.1) if method == "ltt_fdp" else conformal_risk_control(L, T, a)
    th = f["threshold"]; return np.inf if th is None or not np.isfinite(th) else th
TARGETS = [("crc_position", 0.02), ("crc_position", 0.05), ("ltt_fdp", 0.05), ("crc_chart_any_error", 0.10)]
R = 500; rng = np.random.default_rng(20261106); out = {}
for site, key in (("dentist100", "doctor100"), ("karachi248", "aku250")):
    S, C, V, _ = arr(SC[key]["gap"]); n = len(S); out[site] = {}
    for method, a in TARGETS:
        q = LOSS[method][1]; res = {}
        th0 = fit(method, *cal[:3], a); m0 = metrics(S, C, V, th0)
        res["k=0 (internal threshold)"] = {"risk": m0[q], "coverage": m0["coverage"]}
        for k in (10, 20, 40, 80):
            for scheme in ("site", "pooled+site"):
                risks, covs = [], []
                for r in range(R):
                    idx = rng.permutation(n); ci, ti = idx[:k], idx[k:]
                    if scheme == "site": Sc, Cc, Vc = S[ci], C[ci], V[ci]
                    else: Sc, Cc, Vc = (np.concatenate([cal[j], X[ci]]) for j, X in enumerate((S, C, V)))
                    th = fit(method, Sc, Cc, Vc, a); m = metrics(S[ti], C[ti], V[ti], th)
                    risks.append(m[q]); covs.append(m["coverage"])
                risks, covs = np.array(risks), np.array(covs)
                res[f"k={k} {scheme}"] = {"mean_risk": float(risks.mean()), "share_splits_above_target": float((risks > a).mean()),
                                          "risk_p90": float(np.quantile(risks, 0.9)), "mean_coverage": float(covs.mean())}
        out[site][f"{method}@{a}"] = res
        print(site, method, a, "k0", {kk: round(v, 4) for kk, v in res["k=0 (internal threshold)"].items()}, flush=True)
        for kk, v in res.items():
            if kk.startswith("k=0"): continue
            print("   ", kk, f"risk {v['mean_risk']:.4f} above {v['share_splits_above_target']:.2f} p90 {v['risk_p90']:.4f} cov {v['mean_coverage']:.3f}", flush=True)
json.dump(out, open("ana/site_recal.json", "w"), indent=1)
