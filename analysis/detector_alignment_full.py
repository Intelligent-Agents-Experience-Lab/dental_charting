"""R5-full (Issue D): same as detector_alignment.py, but the appearance evidence is each box's full 32-class score vector
(normalised to sum 1, floored at 1e-4) saved by scripts/detect_chart_sets_fullscores.py. Everything else unchanged.
R5: gap-aware alignment as a decoding layer on the 32-class FDI detectors' own outputs (post-hoc).
Evidence per box: the detector's class score s for its class c, smoothed to p(c)=s, p(other)=(1-s)/31 (the detectors
report one class per box). No slot-model or classifier input. Weights fitted on the 233-image selection set at each
threshold of the grid; threshold chosen there by the paper's rule; test sets scored once."""
import sys, json, time; sys.path.insert(0, "ana")
import torch, numpy as np, lib
sys.path.insert(0, str(lib.REPO / "scripts"))
import evaluate_detector_charts as E
from opg_radchart.evaluation.proposal_matching import match_proposals
ga = lib.ga; ga.FLOOR = None
U = "/mnt/user-data/uploads/Dental_Charting"
SETS = {"selection233": (f"{U}/datasets/derived/unified_coco/v0.1.0/instances_calibration.json", "E"),
        "test265": (f"{U}/datasets/derived/test_sets/v1/instances_test_chart.json", None),
        "doctor100": (str(lib.REPO / "datasets/doctor/instances_doctor.json"), None),
        "karachi248": (str(lib.REPO / "datasets/derived/aku_opg250/v0.1.1/instances_all.json"), None)}
_, slot_cfg = None, torch.load(f"{U}/outputs/checkpoints/anatomy/slot_chart_v1_heldout_cached_hash/latest.pt", map_location="cpu", weights_only=False)["config"]
refs = {}
for n, (p, st) in SETS.items():
    items = lib.v2.load_images(p, **slot_cfg.get("targets", {}))
    refs[n] = [it for it in items if st is None or it["fdi_state"] == st]
FDI = lib.FDI_SLOTS
def rows_for(n, dets, t):
    out = []
    for it in refs[n]:
        kept = [d for d in E.nms([d for d in dets.get(int(it["image"]["id"]), []) if d["score"] >= 0.05]) if d["score"] >= t]
        st = [{"label": "tooth_instance", "bbox": d["bbox"]} for d in kept]
        k = len(st)
        lf = torch.full((k, 32), 0.0, dtype=torch.float64)
        for i, d in enumerate(kept):
            v = np.zeros(32)
            for name, q in zip(d["names"], d["class_scores"]):
                v[FDI.index(int(str(name).replace("fdi_", "")))] = q
            v = np.maximum(v / max(v.sum(), 1e-12), 1e-4); v = v / v.sum()
            lf[i] = torch.from_numpy(np.log(v))
        item = {**it, "structures": st, "proposal_to_reference": match_proposals(st, it["structures"], 0.5)}
        out.append({"item": item, "log_ptr": torch.zeros(32, k + 1, dtype=torch.float64), "log_occ": torch.zeros(32, 5, dtype=torch.float64),
                    "log_fdi": lf, "kept": kept})
    return out
def load_full(path):
    p = json.load(open(path)); names = [c["name"] for c in sorted(p["categories"], key=lambda c: c["id"])]
    cat = {int(c["id"]): c["name"] for c in p["categories"]}
    out = {int(im["id"]): [] for im in p["images"]}
    for a in p["annotations"]:
        out[int(a["image_id"])].append({"label": cat[int(a["category_id"])], "score": float(a["score"]), "bbox": a["bbox"],
                                        "class_scores": a["class_scores"], "names": names})
    return out
FIX0 = {"w_ptr": 0.0, "w_occ": 0.0, "w_abs": 0.0}
def params(kind, rows):
    if kind == "order_only":
        return ga.init_params(w_gap=0.0, **FIX0)
    if kind == "learned_no_gap":
        P0 = ga.init_params(w_gap=0.0, **FIX0); tr = ["w_fdi", "w_ins", "w_end"]
    else:
        P0 = ga.init_params(w_gap=0.3, **FIX0); tr = ["w_fdi", "w_ins", "w_end", "w_gap", "c_inc", "c_can", "c_pre", "c_mol"]
    fit_rows = []
    for r in rows:                         # gold chart expressed in detection tokens (undetected reference tooth -> absent)
        ptr = r["item"]["targets"]["pointer"].clone()
        inv = {ref: det for det, ref in r["item"]["proposal_to_reference"].items()}
        for j in range(32):
            v = int(ptr[j])
            if v > 0:
                ptr[j] = inv[v - 1] + 1 if (v - 1) in inv else 0
        fit_rows.append({**r, "item": {**r["item"], "targets": {**r["item"]["targets"], "pointer": ptr}}})
    prep = ga.prepare(fit_rows)
    print("    fit on", len(prep), "jaws", flush=True)
    return ga.fit_batch(ga.prepare_batch(prep), P0, tr, steps=80, lr=0.08)
def score(rows, kind, P=None):
    res = []
    for r in rows:
        if kind == "raw":
            st, rec = E.fdi_detector_records(r["kept"])
            it = r["item"]; item = {**it, "structures": st, "proposal_to_reference": match_proposals(st, refs_struct[id(it)], 0.5)}
            res.append(lib.scored({"item": item}, rec))
        else:
            res.append(lib.scored(r, ga.decode(r, P, with_marginals=False)))
    return res
out = {"protocol": __doc__}
for det in ("fdi_yolo26", "fdi_maskrcnn"):
    D = {n: load_full(f"{U}/outputs/detector_charts/{det}_full/{n}.json") for n in SETS}
    out[det] = {}
    for kind in ("raw", "order_only", "learned_no_gap", "learned_gap"):
        t0 = time.time(); grid = {}
        for t in E.GRID:
            rows = rows_for("selection233", D["selection233"], t)
            refs_struct = {id(r["item"]): next(it["structures"] for it in refs["selection233"] if it["image"]["id"] == r["item"]["image"]["id"]) for r in rows}
            P = None if kind == "raw" else params(kind, rows)
            grid[t] = (E.point(score(rows, kind, P)), P)
        tbest = E.choose({t: v[0] for t, v in grid.items()}); P = grid[tbest][1]
        entry = {"threshold": tbest, "selection": grid[tbest][0], "params": None if P is None else {k: round(float(v), 4) for k, v in P.items()}}
        for n in ("test265", "doctor100", "karachi248"):
            rows = rows_for(n, D[n], tbest)
            refs_struct = {id(r["item"]): next(it["structures"] for it in refs[n] if it["image"]["id"] == r["item"]["image"]["id"]) for r in rows}
            sc = score(rows, kind, P); entry[n] = sc
        out[det][kind] = entry
        print(det, kind, "t", tbest, {n: (round(E.point(entry[n])["slot_accuracy"], 4), round(E.point(entry[n])["all_slots_correct_image_rate"], 3)) for n in ("test265", "doctor100", "karachi248")}, f"{time.time()-t0:.0f}s", flush=True)
    for n in ("test265", "doctor100", "karachi248"):
        out[det][f"paired_{n}"] = {k: E.paired(out[det][k][n], out[det]["raw"][n]) for k in ("order_only", "learned_no_gap", "learned_gap")}
        out[det][f"paired_{n}"]["gap_vs_nogap"] = E.paired(out[det]["learned_gap"][n], out[det]["learned_no_gap"][n])
        print("  ", n, {k: [round(x, 3) for x in v["diff_all_correct"]] + [round(v["mcnemar_a_only_b_only_p"][2], 4)] for k, v in out[det][f"paired_{n}"].items()})
summ = {det: {k: (v if not k.startswith(("raw", "order", "learned")) else {kk: (E.point(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()}) for k, v in d.items()} for det, d in out.items() if det != "protocol"}
json.dump({"protocol": __doc__, **summ}, open("ana/detector_alignment_full.json", "w"), indent=1, default=float)
