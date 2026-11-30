"""Option 1 (post-hoc, after the second review): YOLO26m's class scores as extra appearance evidence in the alignment.

Pre-specified before any test scoring:
  evidence  each box (reference or structure-detector) is matched to the YOLO26m detection with the highest IoU >= 0.5
            (YOLO detections >= 0.05 after class-agnostic NMS 0.7). p_c = YOLO's raw sigmoid score of class c; if
            sum_c p_c < 1 the remainder is spread evenly, else p is normalised; floor 1e-4. Unmatched box: uniform.
  fusion    log_fdi' = log_softmax(log_fdi + beta * log p_yolo); the alignment's 11 weights stay frozen.
  beta      chosen on selection233 (held out from YOLO26m, the chart model and every test set) with reference boxes,
            over {0, 0.25, 0.5, 1, 2, 4}: max fully correct charts, then slot accuracy, then the smaller beta.
            (The chart validation partition is not used: YOLO26m's checkpoint was selected on it.)
  end to end  structure-detector boxes; the score threshold for the new method chosen on selection233 by the paper's rule.
  test      each test set scored once; comparisons paired against the selected gap-aware model and YOLO26m's own chart.
"""
import sys, json, pickle, time; sys.path.insert(0, "ana"); sys.path.insert(0, ".")
import numpy as np, torch, lib
sys.path.insert(0, str(lib.REPO / "scripts"))
import evaluate_detector_charts as E
from opg_radchart.evaluation.proposal_matching import match_proposals
U = "/mnt/user-data/uploads/Dental_Charting"; torch.set_num_threads(2)
cfg = {"feature_cache": "outputs/slot_chart_features/detector_boxes_yolo_cloud",
       "models": {"slot_checkpoint": f"{U}/outputs/checkpoints/anatomy/slot_chart_v1_heldout_cached_hash/latest.pt",
                  "fdi_checkpoint": f"{U}/outputs/checkpoints/anatomy/contextual_fdi_v1_heldout/latest.pt",
                  "gap_params": str(lib.W / "gap_alignment_params.pt"), "encoder": "condition_checkpoint",
                  "condition_checkpoint": f"{U}/outputs/checkpoints/conditions/anatomical_graph_v1_heldout/full_seed20261023_propensity/latest.pt"}}
models = E.Models(cfg, "cpu")
FDI = list(lib.FDI_SLOTS)
BETAS = [0, 0.25, 0.5, 1, 2, 4]
SPECS = {"selection233": {"annotations": str(lib.REPO / "datasets/derived/unified_coco/v0.1.0/instances_calibration.json"), "require_state": "E", "image_root": "datasets/derived/unified_coco/v0.1.0"},
         "test265": {"annotations": f"{U}/datasets/derived/test_sets/v1/instances_test_chart.json", "image_root": "datasets/derived/unified_coco/v0.1.0"},
         "doctor100": {"annotations": str(lib.REPO / "datasets/doctor/instances_doctor.json"), "image_root": "datasets/derived/unified_coco/v0.1.0"},
         "karachi248": {"annotations": str(lib.REPO / "datasets/derived/aku_opg250/v0.1.1/instances_all.json"), "image_root": "datasets/derived/aku_opg250/v0.1.1"}}
REFROWS = {"test265": "test265", "doctor100": "doctor100", "karachi248": "aku250"}

def yolo_dets(name):
    p = json.load(open(f"{U}/outputs/detector_charts/fdi_yolo26_full/{name}.json"))
    names = [c["name"] for c in sorted(p["categories"], key=lambda c: c["id"])]
    order = [FDI.index(int(n.replace("fdi_", ""))) for n in names]
    out = {int(im["id"]): [] for im in p["images"]}
    for a in p["annotations"]:
        v = np.zeros(32); v[order] = a["class_scores"]
        out[int(a["image_id"])].append({"label": "y", "score": float(a["score"]), "bbox": a["bbox"], "v": v})
    return {k: E.nms(d) for k, d in out.items()}

def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy; return i / (a[2] * a[3] + b[2] * b[3] - i)

def log_yolo(structures, dets):
    L = torch.zeros(len(structures), 32, dtype=torch.float64)
    for k, s in enumerate(structures):
        best, bi = 0.5, None
        for d in dets:
            u = iou(s["bbox"], d["bbox"])
            if u >= best: best, bi = u, d
        if bi is None: continue
        v = bi["v"].copy(); t = v.sum()
        v = v + (1 - t) / 32 if t < 1 else v / t
        v = np.maximum(v, 1e-4); v /= v.sum()
        L[k] = torch.from_numpy(np.log(v)) + np.log(32)          # uniform -> 0
    return L

def with_yolo(row, L, beta):
    if beta == 0 or not len(L): return row
    return {**row, "log_fdi": torch.log_softmax(row["log_fdi"].double() + beta * L, -1).float()}

def gap_scored(row, L, beta):
    r = with_yolo(row, L, beta); return lib.scored(r, lib.ga.decode(r, lib.P, with_marginals=False))

def ref_rows_selection():
    sp = SPECS["selection233"]
    items = E.v2.load_images(sp["annotations"], **models.slot_cfg.get("targets", {}))
    items = [it for it in items if it["fdi_state"] == "E"]
    cache, same = models.feature_cache(lib.REPO / sp["image_root"]); assert same
    rows = []
    for it in items:
        boxes = [s["bbox"] for s in it["structures"]]
        f, g = cache(it["image"], boxes)
        with torch.no_grad():
            lp, lo = E.s3.ensemble_log_probs([models.slot(f, g)])
        rows.append({"item": it, "log_ptr": lp, "log_occ": lo, "log_fdi": models.classifier_log_probs(f, g)})
    return rows

def det_rows(name, t, spec_dets):
    sp = {"name": name, **SPECS[name], "structure_detections": spec_dets}
    prep = E.prepare_set(sp, models, 0.05); rows = []
    for p in prep:
        it = p["item"]; idx = [k for k, d in enumerate(p["dets"]) if d["score"] >= t]
        st = [{"label": p["dets"][k]["label"], "bbox": p["dets"][k]["bbox"]} for k in idx]
        item = {**it, "structures": st, "proposal_to_reference": match_proposals(st, it["structures"], 0.5)}
        sel = torch.tensor(idx, dtype=torch.long)
        with torch.no_grad():
            lp, lo = E.s3.ensemble_log_probs([models.slot(p["f"][sel], p["g"][sel])])
        rows.append({"item": item, "log_ptr": lp, "log_occ": lo, "log_fdi": models.classifier_log_probs(p["fc"][sel], p["g"][sel])})
    return prep, rows

stage = sys.argv[1] if __name__ == "__main__" else "none"
if stage == "check":      # reference-box rows built here must equal the cached ones (test265, first 20 images)
    sp = SPECS["test265"]; items = E.v2.load_images(sp["annotations"], **models.slot_cfg.get("targets", {}))[:20]
    cache, _ = models.feature_cache(lib.REPO / sp["image_root"]); cached = {r["item"]["image"]["id"]: r for r in lib.rows("test265")}
    for it in items:
        f, g = cache(it["image"], [s["bbox"] for s in it["structures"]])
        lf = models.classifier_log_probs(f, g); c = cached[it["image"]["id"]]
        print(it["image"]["id"], float((lf - c["log_fdi"]).abs().max()))
elif stage == "select":
    t0 = time.time(); Y = yolo_dets("selection233"); rows = ref_rows_selection()
    Ls = [log_yolo(r["item"]["structures"], Y[int(r["item"]["image"]["id"])]) for r in rows]
    matched = np.mean([float((L != 0).any(1).float().mean()) for L in Ls if len(L)])
    ref = {b: E.point([gap_scored(r, L, b) for r, L in zip(rows, Ls)]) for b in BETAS}
    beta = max(BETAS, key=lambda b: (round(ref[b]["all_slots_correct_image_rate"], 6), round(ref[b]["slot_accuracy"], 6), -b))
    print("reference boxes", {b: (round(v["slot_accuracy"], 4), round(v["all_slots_correct_image_rate"], 3)) for b, v in ref.items()}, "matched", round(matched, 3), "beta", beta, flush=True)
    prep, _ = det_rows("selection233", 0.05, f"{U}/outputs/detector_charts/structure_exhaustive/selection233.json")
    grid = {}
    for t in E.GRID:
        _, rws = None, []
        for p in prep:
            it = p["item"]; idx = [k for k, d in enumerate(p["dets"]) if d["score"] >= t]
            st = [{"label": p["dets"][k]["label"], "bbox": p["dets"][k]["bbox"]} for k in idx]
            item = {**it, "structures": st, "proposal_to_reference": match_proposals(st, it["structures"], 0.5)}
            sel = torch.tensor(idx, dtype=torch.long)
            with torch.no_grad():
                lp, lo = E.s3.ensemble_log_probs([models.slot(p["f"][sel], p["g"][sel])])
            row = {"item": item, "log_ptr": lp, "log_occ": lo, "log_fdi": models.classifier_log_probs(p["fc"][sel], p["g"][sel])}
            rws.append(gap_scored(row, log_yolo(st, Y[int(it["image"]["id"])]), beta))
        grid[t] = E.point(rws); print(" t", t, grid[t], flush=True)
    tb = E.choose(grid)
    json.dump({"protocol": __doc__, "beta": beta, "reference_boxes": {str(b): v for b, v in ref.items()}, "matched_share": matched,
               "end_to_end_grid": {str(t): v for t, v in grid.items()}, "threshold": tb}, open("ana/yolo_evidence_selection.json", "w"), indent=1)
    print("beta", beta, "threshold", tb, f"{time.time()-t0:.0f}s")
elif stage == "final":
    sel = json.load(open("ana/yolo_evidence_selection.json")); beta, tb = sel["beta"], sel["threshold"]
    yt = json.load(open(f"{U}/outputs/metrics/detector_charts_exhaustive/selection.json"))["chosen_threshold"]["fdi_yolo26"]
    res = {}
    for name in sys.argv[2:]:
        t0 = time.time(); Y = yolo_dets(name); blk = {}
        # reference boxes
        rr = lib.rows(REFROWS[name])
        base = [gap_scored(r, None, 0) for r in rr]
        new = [gap_scored(r, log_yolo(r["item"]["structures"], Y.get(int(r["item"]["image"]["id"]), [])), beta) for r in rr]
        blk["reference_boxes"] = {"gap": lib.summary(base), "gap_plus_yolo": lib.summary(new), "paired": E.paired(new, base)}
        # end to end on structure-detector boxes
        prep, rows = det_rows(name, 0.05, f"{U}/outputs/detector_charts/structure_exhaustive/{name}.json")
        def at(t, b):
            out = []
            for p in prep:
                it = p["item"]; idx = [k for k, d in enumerate(p["dets"]) if d["score"] >= t]
                st = [{"label": p["dets"][k]["label"], "bbox": p["dets"][k]["bbox"]} for k in idx]
                item = {**it, "structures": st, "proposal_to_reference": match_proposals(st, it["structures"], 0.5)}
                sel_ = torch.tensor(idx, dtype=torch.long)
                with torch.no_grad():
                    lp, lo = E.s3.ensemble_log_probs([models.slot(p["f"][sel_], p["g"][sel_])])
                row = {"item": item, "log_ptr": lp, "log_occ": lo, "log_fdi": models.classifier_log_probs(p["fc"][sel_], p["g"][sel_])}
                out.append(gap_scored(row, log_yolo(st, Y[int(it["image"]["id"])]) if b else None, b))
            return out
        e_new, e_gap = at(tb, beta), at(0.8, 0)
        items = [p["item"] for p in prep]
        e_yolo, _ = E.score_fdi_detector(items, E.load_detections(f"{U}/outputs/detector_charts/fdi_yolo26/{name}.json"), yt, 0.05)
        blk["end_to_end"] = {"thresholds": {"gap_plus_yolo": tb, "gap": 0.8, "fdi_yolo26": yt},
                             "gap_plus_yolo": E.summary(e_new), "gap": E.summary(e_gap), "fdi_yolo26": E.summary(e_yolo),
                             "paired_vs_gap": E.paired(e_new, e_gap), "paired_vs_fdi_yolo26": E.paired(e_new, e_yolo)}
        res[name] = blk; pickle.dump({"ref": (base, new), "e2e": (e_new, e_gap, e_yolo)}, open(f"ana/yolo_evidence_scored_{name}.pkl", "wb"))
        f = lambda s: (s["slot_accuracy"]["estimate"], s["all_slots_correct_image_rate"]["estimate"])
        print(name, "ref", f(blk["reference_boxes"]["gap"]), "->", f(blk["reference_boxes"]["gap_plus_yolo"]),
              "| e2e gap", f(blk["end_to_end"]["gap"]), "new", f(blk["end_to_end"]["gap_plus_yolo"]), "yolo", f(blk["end_to_end"]["fdi_yolo26"]), f"{time.time()-t0:.0f}s", flush=True)
        for k in ("paired_vs_gap", "paired_vs_fdi_yolo26"):
            v = blk["end_to_end"][k]; print("  ", k, [round(x, 4) for x in v["diff_slot_accuracy"]], [round(x, 4) for x in v["diff_all_correct"]], v["mcnemar_a_only_b_only_p"], flush=True)
        v = blk["reference_boxes"]["paired"]; print("   ref new-vs-gap", [round(x, 4) for x in v["diff_slot_accuracy"]], [round(x, 4) for x in v["diff_all_correct"]], v["mcnemar_a_only_b_only_p"], flush=True)
        json.dump(res, open("ana/yolo_evidence_final.json", "w"), indent=1)
