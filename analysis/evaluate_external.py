"""Frozen one-shot evaluation on an unseen external set (protocol: outputs/runbooks/external_inredd/PROTOCOL.md).

    python ana/evaluate_external.py <instances.json> <image_root> <structure_dets.json> <yolo_full_dets.json> <out_dir>

Nothing is fitted or chosen here: alignment weights (C, B), fusion weights, beta, all thresholds and risk-control
thresholds are the frozen values below. Refuses to run if <out_dir>/results.json exists."""
import sys, json, pickle, time
from pathlib import Path
sys.path.insert(0, "ana"); sys.path.insert(0, ".")
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]          # yolo_evidence must not see a stage argument
import numpy as np, torch, lib
import yolo_evidence as Y
from risk_revision_lib import arr, metrics
from opg_radchart.calibration.risk_control import slot_loss_matrix, conformal_risk_control
from opg_radchart.models.anatomy_decoder.slot_chart import OCCUPANCY
from collections import Counter
E = Y.E; models = Y.models
ANN, ROOT, SDET, YDET, OUT = ARGS; OUT = Path(OUT); OUT.mkdir(parents=True, exist_ok=True)
if (OUT / "results.json").exists(): sys.exit(f"{OUT/'results.json'} exists: the external set is scored once")
# ---------------- frozen values (see protocol)
PB = {k: torch.tensor(v, dtype=torch.float64) for k, v in json.load(open("ana/ablations.json"))["B_learned_no_gap"]["params"].items()}
BETA, T_EXT, T_GAP, T_FUSED, T_YOLO = 4, 0.6, 0.8, 0.6, 0.3
LAMBDA = {"crc_position@0.02": 0.906, "crc_position@0.05": 0.506, "ltt_fdp@0.05": 0.948,
          "crc_chart_any_error@0.05": 0.988, "crc_chart_any_error@0.1": 0.948}
SEED, DRAWS, KS = 20261106, 500, (40, 80)
t0 = time.time()
items = E.v2.load_images(ANN, **models.slot_cfg.get("targets", {}))
cache, same = models.feature_cache(Path(ROOT) if Path(ROOT).is_absolute() else lib.REPO / ROOT); assert same
Yd = Y.yolo_dets_path = None
def load_yolo(path):
    p = json.load(open(path)); names = [c["name"] for c in sorted(p["categories"], key=lambda c: c["id"])]
    order = [Y.FDI.index(int(n.replace("fdi_", ""))) for n in names]; out = {int(im["id"]): [] for im in p["images"]}
    for a in p["annotations"]:
        v = np.zeros(32); v[order] = a["class_scores"]
        out[int(a["image_id"])].append({"label": "y", "score": float(a["score"]), "bbox": a["bbox"], "v": v})
    return {k: E.nms(d) for k, d in out.items()}
YD = load_yolo(YDET)
def row_for(it, boxes, f, g, fc=None):
    with torch.no_grad():
        lp, lo = E.s3.ensemble_log_probs([models.slot(f, g)])
    return {"item": {**it, "structures": boxes} if boxes is not it["structures"] else it, "log_ptr": lp, "log_occ": lo,
            "log_fdi": models.classifier_log_probs(f if fc is None else fc, g)}
def dec(row, method, L=None):
    if method == "fused": rec = lib.fused_records(row)
    elif method == "B": rec = lib.ga.decode(row, PB, with_marginals=False)
    elif method == "C": rec = lib.ga.decode(row, lib.P)
    elif method == "C+YOLO": r2 = Y.with_yolo(row, L, BETA); rec = lib.ga.decode(r2, lib.P); row = r2
    return lib.scored(row, rec)
# ---------------- reference boxes
REF = {m: [] for m in ("fused", "B", "C", "C+YOLO")}
for it in items:
    boxes = [s["bbox"] for s in it["structures"]]
    if boxes: f, g = cache(it["image"], boxes)
    else: f, g = torch.empty(0, 384), torch.empty(0, 4)
    row = row_for(it, it["structures"], f, g)
    L = Y.log_yolo(it["structures"], YD.get(int(it["image"]["id"]), []))
    for m in REF: REF[m].append(dec(row, m, L))
print("reference boxes done", f"{time.time()-t0:.0f}s", flush=True)
# ---------------- end to end
prep = E.prepare_set({"name": "external", "annotations": ANN, "image_root": ROOT, "structure_detections": SDET}, models, 0.05)
def e2e(t, method):
    out = []
    for p in prep:
        it = p["item"]; idx = [k for k, d in enumerate(p["dets"]) if d["score"] >= t]
        st = [{"label": p["dets"][k]["label"], "bbox": p["dets"][k]["bbox"]} for k in idx]
        item = {**it, "structures": st, "proposal_to_reference": E.match_proposals(st, it["structures"], 0.5)}
        sel = torch.tensor(idx, dtype=torch.long)
        with torch.no_grad():
            lp, lo = E.s3.ensemble_log_probs([models.slot(p["f"][sel], p["g"][sel])])
        row = {"item": item, "log_ptr": lp, "log_occ": lo, "log_fdi": models.classifier_log_probs(p["fc"][sel], p["g"][sel])}
        out.append(dec(row, method, Y.log_yolo(st, YD.get(int(it["image"]["id"]), [])) if method == "C+YOLO" else None))
    return out
END = {"fused": e2e(T_FUSED, "fused"), "C": e2e(T_GAP, "C"), "C+YOLO": e2e(T_EXT, "C+YOLO")}
END["YOLO26m"], _ = E.score_fdi_detector([p["item"] for p in prep], E.load_detections(YDET), T_YOLO, 0.05)
print("end to end done", f"{time.time()-t0:.0f}s", flush=True)
# ---------------- statistics
res = {"n_images": len(items), "frozen": {"beta": BETA, "thresholds": {"C+YOLO": T_EXT, "C": T_GAP, "fused": T_FUSED, "YOLO26m": T_YOLO}, "lambda": LAMBDA}}
res["reference_boxes"] = {m: lib.summary(v) for m, v in REF.items()}
res["end_to_end"] = {m: lib.summary(v) for m, v in END.items()}
H = {"H1_C_vs_fused": E.paired(REF["C"], REF["fused"]), "H2_C_vs_B": E.paired(REF["C"], REF["B"])}
ps = sorted(H, key=lambda k: H[k]["mcnemar_a_only_b_only_p"][2]); holm = {}
for i, k in enumerate(ps):
    holm[k] = min(1.0, max([H[j]["mcnemar_a_only_b_only_p"][2] * (len(ps) - ps.index(j)) for j in ps[: i + 1]]))
res["primary"] = {k: {**v, "holm_p": holm[k]} for k, v in H.items()}
res["secondary"] = {"S1_e2e_C_vs_YOLO26m": E.paired(END["C"], END["YOLO26m"]),
                    "S2_e2e_CYOLO_vs_YOLO26m": E.paired(END["C+YOLO"], END["YOLO26m"]),
                    "S2_noninferiority_slot_margin_-0.01": None,
                    "S3_ref_CYOLO_vs_C": E.paired(REF["C+YOLO"], REF["C"]),
                    "S4_e2e_C_vs_fused": E.paired(END["C"], END["fused"])}
lo = res["secondary"]["S2_e2e_CYOLO_vs_YOLO26m"]["diff_slot_accuracy"][1]
res["secondary"]["S2_noninferiority_slot_margin_-0.01"] = {"ci_low": lo, "non_inferior": bool(lo > -0.01)}
# ---------------- risk control (frozen thresholds, C on reference boxes) and site recalibration
S, C, V, _ = arr([{**s, "group": "ext"} for s in REF["C"]])
res["risk_frozen"] = {k: metrics(S, C, V, th) for k, th in LAMBDA.items()}
rng = np.random.default_rng(SEED); T = np.linspace(0, 1, 501); rec = {}
for a in (0.02, 0.05):
    for k in KS:
        r_, c_ = [], []
        for _ in range(DRAWS):
            idx = rng.permutation(len(S)); ci, ti = idx[:k], idx[k:]
            Lm, _ = slot_loss_matrix(S[ci], C[ci], V[ci], T); th = conformal_risk_control(Lm, T, a)["threshold"]
            th = np.inf if th is None or not np.isfinite(th) else th; m = metrics(S[ti], C[ti], V[ti], th)
            r_.append(m["error_per_assessable_position"]); c_.append(m["coverage"])
        rec[f"crc_position@{a}_k{k}"] = {"mean_risk": float(np.mean(r_)), "share_above": float((np.array(r_) > a).mean()), "mean_coverage": float(np.mean(c_))}
res["risk_site_recalibration"] = rec
# ---------------- occupancy (C, reference boxes)
conf = Counter()
for it, img in zip(items, REF["C"]):
    occ_t = it["targets"]["occupancy"].tolist()
    for j, s in enumerate(img["slots"]):
        if s["assessable"]: conf[(OCCUPANCY[occ_t[j]], s["occupancy"] if s["occupancy"] in OCCUPANCY else "absent")] += 1
occ = {}
for c in OCCUPANCY:
    tp = conf[(c, c)]; fn = sum(v for (r, p_), v in conf.items() if r == c and p_ != c)
    fp = sum(v for (r, p_), v in conf.items() if r != c and p_ == c); tn = sum(conf.values()) - tp - fn - fp
    occ[c] = {"support": tp + fn, "sensitivity": tp / (tp + fn) if tp + fn else None, "specificity": tn / (tn + fp) if tn + fp else None,
              "reported": tp + fn >= 10}
occ["confusion"] = {f"{r}->{p_}": v for (r, p_), v in conf.items()}
res["occupancy"] = occ
pickle.dump({"ref": REF, "end": END}, open(OUT / "scored.pkl", "wb"))
json.dump(res, open(OUT / "results.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ("reference_boxes", "end_to_end")}, indent=0)[:3000]); print("primary", {k: (v["diff_all_correct"], v["mcnemar_a_only_b_only_p"], v["holm_p"]) for k, v in res["primary"].items()})
print(f"done {time.time()-t0:.0f}s")
