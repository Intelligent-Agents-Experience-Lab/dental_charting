"""Combined pipeline (post-hoc, added after the second review): YOLO26m's boxes as the box source for the chart model,
classifier and alignment. YOLO's FDI class is discarded (every box becomes tooth_instance); everything else follows
the pre-specified detector-box protocol: class-agnostic NMS 0.7, matching IoU 0.5, grid 0.3..0.8, threshold chosen per
method on selection233 only (max all-correct, then slot accuracy, then higher threshold), test sets scored once.
Methods: slot_chart, fused, gap (C, frozen), gap_nogap (B). Reference comparisons: fdi_yolo26 (its own chart) and
gap on the retrained structure detector's boxes (t=0.8, as in the paper)."""
import sys, json, time, pickle; sys.path.insert(0, "ana"); sys.path.insert(0, ".")
import torch, lib
sys.path.insert(0, str(lib.REPO / "scripts"))
import evaluate_detector_charts as E
U = "/mnt/user-data/uploads/Dental_Charting"
torch.set_num_threads(2)
cfg = {"feature_cache": "outputs/slot_chart_features/detector_boxes_yolo_cloud",
       "models": {"slot_checkpoint": f"{U}/outputs/checkpoints/anatomy/slot_chart_v1_heldout_cached_hash/latest.pt",
                  "fdi_checkpoint": f"{U}/outputs/checkpoints/anatomy/contextual_fdi_v1_heldout/latest.pt",
                  "gap_params": str(lib.W / "gap_alignment_params.pt"), "encoder": "condition_checkpoint",
                  "condition_checkpoint": f"{U}/outputs/checkpoints/conditions/anatomical_graph_v1_heldout/full_seed20261023_propensity/latest.pt"}}
models = E.Models(cfg, "cpu")
PB = {k: torch.tensor(v, dtype=torch.float64) for k, v in json.load(open("ana/ablations.json"))["B_learned_no_gap"]["params"].items()}
METHODS = ["slot_chart", "fused", "gap"]
SPECS = {"selection233": {"annotations": str(lib.REPO / "datasets/derived/unified_coco/v0.1.0/instances_calibration.json"), "require_state": "E", "image_root": "datasets/derived/unified_coco/v0.1.0"},
         "test265": {"annotations": f"{U}/datasets/derived/test_sets/v1/instances_test_chart.json", "image_root": "datasets/derived/unified_coco/v0.1.0"},
         "doctor100": {"annotations": str(lib.REPO / "datasets/doctor/instances_doctor.json"), "image_root": "datasets/derived/unified_coco/v0.1.0"},
         "karachi248": {"annotations": str(lib.REPO / "datasets/derived/aku_opg250/v0.1.1/instances_all.json"), "image_root": "datasets/derived/aku_opg250/v0.1.1"}}
TMP = lib.W / "yolo_boxes_tmp"; TMP.mkdir(exist_ok=True)
def relabel(name):
    d = json.load(open(f"{U}/outputs/detector_charts/fdi_yolo26/{name}.json"))
    d["categories"] = [{"id": c["id"], "name": "tooth_instance"} for c in d["categories"]]
    p = TMP / f"{name}.json"; json.dump(d, open(p, "w")); return str(p)
def score_all(prep, t, methods):
    sc, q = E.score_structure_methods(prep, models, t, [m for m in methods if m != "gap_nogap"]) if any(m != "gap_nogap" for m in methods) else ({}, None)
    if "gap_nogap" in methods:
        rows = []
        for p in prep:
            it = p["item"]; idx = [k for k, d in enumerate(p["dets"]) if d["score"] >= t]
            st = [{"label": p["dets"][k]["label"], "bbox": p["dets"][k]["bbox"]} for k in idx]
            item = {**it, "structures": st, "proposal_to_reference": E.match_proposals(st, it["structures"], 0.5)}
            sel = torch.tensor(idx, dtype=torch.long)
            with torch.no_grad():
                lp, lo = E.s3.ensemble_log_probs([models.slot(p["f"][sel], p["g"][sel])])
            row = {"item": item, "log_ptr": lp, "log_occ": lo, "log_fdi": models.classifier_log_probs(p["fc"][sel], p["g"][sel])}
            rows.append(E.scored_image(item, lib.ga.decode(row, PB, with_marginals=False)))
        sc["gap_nogap"] = rows
    return sc, q
ALL = METHODS + ["gap_nogap"]
out = {"protocol": __doc__}
stage = sys.argv[1]
if stage == "select":
    sp = {"name": "selection233", **SPECS["selection233"], "structure_detections": relabel("selection233")}
    t0 = time.time(); prep = E.prepare_set(sp, models, 0.05); grid = {m: {} for m in ALL}; qual = {}
    for t in E.GRID:
        sc, q = score_all(prep, t, ALL); qual[t] = q
        for m in ALL: grid[m][t] = E.point(sc[m])
        print("t", t, {m: round(grid[m][t]["all_slots_correct_image_rate"], 3) for m in ALL}, q, flush=True)
    chosen = {m: E.choose(grid[m]) for m in ALL}
    json.dump({"chosen": chosen, "grid": {m: {str(t): v for t, v in g.items()} for m, g in grid.items()}, "detector": {str(k): v for k, v in qual.items()}},
              open("ana/yolo_boxes_selection.json", "w"), indent=1)
    print("chosen", chosen, f"{time.time()-t0:.0f}s")
else:
    sel = json.load(open("ana/yolo_boxes_selection.json")); chosen = {m: float(t) for m, t in sel["chosen"].items()}
    yolo_t = json.load(open(f"{U}/outputs/metrics/detector_charts_exhaustive/selection.json"))["chosen_threshold"]["fdi_yolo26"]
    res = {}
    for name in sys.argv[2:]:
        t0 = time.time()
        sp = {"name": name, **SPECS[name], "structure_detections": relabel(name)}
        prep = E.prepare_set(sp, models, 0.05); sc = {}
        for t in sorted(set(chosen.values())):
            s, _ = score_all(prep, t, [m for m in ALL if chosen[m] == t]); sc.update(s)
        items = [p["item"] for p in prep]
        sc["fdi_yolo26"], _ = E.score_fdi_detector(items, E.load_detections(f"{U}/outputs/detector_charts/fdi_yolo26/{name}.json"), yolo_t, 0.05)
        sp2 = {"name": name, **SPECS[name], "structure_detections": f"{U}/outputs/detector_charts/structure_exhaustive/{name}.json"}
        prep2 = E.prepare_set(sp2, models, 0.05)
        s2, _ = E.score_structure_methods(prep2, models, 0.8, ["gap"]); sc["gap_structure_boxes"] = s2["gap"]
        blk = {"thresholds": {**chosen, "fdi_yolo26": yolo_t, "gap_structure_boxes": 0.8},
               "methods": {m: E.summary(v) for m, v in sc.items()},
               "paired": {"gap_yolo_vs_fdi_yolo26": E.paired(sc["gap"], sc["fdi_yolo26"]),
                          "gap_yolo_vs_gap_structure": E.paired(sc["gap"], sc["gap_structure_boxes"]),
                          "gap_yolo_vs_nogap_yolo": E.paired(sc["gap"], sc["gap_nogap"]),
                          "gap_yolo_vs_fused_yolo": E.paired(sc["gap"], sc["fused"])}}
        res[name] = blk
        pickle.dump(sc, open(f"ana/yolo_boxes_scored_{name}.pkl", "wb"))
        print(name, {m: (v["slot_accuracy"]["estimate"], v["all_slots_correct_image_rate"]["estimate"]) for m, v in blk["methods"].items()}, f"{time.time()-t0:.0f}s", flush=True)
        for k, v in blk["paired"].items(): print("  ", k, [round(x, 4) for x in v["diff_slot_accuracy"]], [round(x, 4) for x in v["diff_all_correct"]], v["mcnemar_a_only_b_only_p"], flush=True)
        json.dump(res, open("ana/yolo_boxes_final_" + "_".join(sys.argv[2:]) + ".json", "w"), indent=1)
