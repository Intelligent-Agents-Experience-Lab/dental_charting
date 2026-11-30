"""Repeated random calibration/test splits for chart-level CRC (post-hoc check of the guarantee's behaviour)."""
import sys, json
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1] / "repo"; sys.path.insert(0, str(REPO / "src"))
from opg_radchart.calibration.risk_control import slot_loss_matrix, conformal_risk_control, evaluate_threshold
files = {"gap": REPO / "outputs/slot_chart/predictions_gap_risk_control_v0.1.1.json",
         "slot": REPO / sys.argv[1] if len(sys.argv) > 1 else None}
T = np.linspace(0, 1, 501)
def load(p):
    d = json.loads(Path(p).read_text())
    S, C, V, G, part = [], [], [], [], []
    for im in d["images"]:
        S.append([s["score"] for s in im["slots"]]); C.append([s["correct"] for s in im["slots"]])
        V.append([s["assessable"] for s in im["slots"]]); G.append(im["group"]); part.append(im["partition"])
    return np.array(S, float), np.array(C, bool), np.array(V, bool), np.array(G), np.array(part)
out = {}
for name, p in files.items():
    if p is None or not p.exists(): continue
    S, C, V, G, part = load(p)
    loss, cov = slot_loss_matrix(S, C, V, T)
    n = len(S); rng = np.random.default_rng(20261103); res = {}
    # original split, per source at alpha=0.05
    cal = part == "calibration"; te = ~cal
    for a in (0.01, 0.02, 0.05, 0.10):
        fit = conformal_risk_control(loss[cal], T, a)
        ev = evaluate_threshold(S[te], C[te], V[te], fit["threshold"], groups=G[te])
        res.setdefault("original_split", {})[str(a)] = ev
        errs, covs = [], []
        for _ in range(500):
            k = rng.permutation(n); c, t = k[: n // 2], k[n // 2:]
            th = conformal_risk_control(loss[c], T, a)["threshold"]
            e = evaluate_threshold(S[t], C[t], V[t], th)
            errs.append(e["slot_error_rate"]); covs.append(e["coverage"])
        errs, covs = np.array(errs), np.array(covs)
        res.setdefault("repeated_splits", {})[str(a)] = {
            "n_splits": 500, "mean_error": float(errs.mean()), "error_p05_p95": [float(np.quantile(errs, .05)), float(np.quantile(errs, .95))],
            "share_splits_error_le_alpha": float((errs <= a).mean()), "mean_coverage": float(covs.mean()),
            "coverage_p05_p95": [float(np.quantile(covs, .05)), float(np.quantile(covs, .95))]}
        r = res["repeated_splits"][str(a)]
        print(name, a, f"mean err {r['mean_error']:.4f} [{r['error_p05_p95'][0]:.4f},{r['error_p05_p95'][1]:.4f}] <=a {r['share_splits_error_le_alpha']:.2f} cov {r['mean_coverage']:.3f} [{r['coverage_p05_p95'][0]:.3f},{r['coverage_p05_p95'][1]:.3f}]", flush=True)
    out[name] = res
json.dump(out, open(Path(__file__).parent / "risk_splits.json", "w"), indent=1)
