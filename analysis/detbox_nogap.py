"""R4: the learned no-gap CRF (B) end to end on the retrained structure detector's boxes, at the full model's
selected threshold (0.8), with the full model (C) recomputed as a check against final.json (post-hoc)."""
import sys, json, time; sys.path.insert(0, "ana"); sys.path.insert(0, ".")
import torch, lib, run_eval
sys.path.insert(0, str(lib.REPO / "scripts"))
import evaluate_detector_charts as E
U = "/mnt/user-data/uploads/Dental_Charting"
torch.set_num_threads(2)
cfg = {"feature_cache": "outputs/slot_chart_features/detector_boxes_exhaustive_cloud",
       "models": {"slot_checkpoint": f"{U}/outputs/checkpoints/anatomy/slot_chart_v1_heldout_cached_hash/latest.pt",
                  "fdi_checkpoint": f"{U}/outputs/checkpoints/anatomy/contextual_fdi_v1_heldout/latest.pt",
                  "gap_params": str(lib.W / "gap_alignment_params.pt"), "encoder": "condition_checkpoint",
                  "condition_checkpoint": f"{U}/outputs/checkpoints/conditions/anatomical_graph_v1_heldout/full_seed20261023_propensity/latest.pt"}}
models = E.Models(cfg, "cpu")
abl = json.load(open("ana/ablations.json"))
PB = {k: torch.tensor(v, dtype=torch.float64) for k, v in abl["B_learned_no_gap"]["params"].items()}
specs = [{"name": "test265", "annotations": f"{U}/datasets/derived/test_sets/v1/instances_test_chart.json", "image_root": "datasets/derived/unified_coco/v0.1.0"},
         {"name": "doctor100", "annotations": str(lib.REPO / "datasets/doctor/instances_doctor.json"), "image_root": "datasets/derived/unified_coco/v0.1.0"},
         {"name": "karachi248", "annotations": str(lib.REPO / "datasets/derived/aku_opg250/v0.1.1/instances_all.json"), "image_root": "datasets/derived/aku_opg250/v0.1.1"}]
out = {}
only = set(sys.argv[1:])
for sp in specs:
    if only and sp["name"] not in only: continue
    sp["structure_detections"] = f"{U}/outputs/detector_charts/structure_exhaustive/{sp['name']}.json"
    t0 = time.time(); prep = E.prepare_set(sp, models, 0.05)
    sc, q = E.score_structure_methods(prep, models, 0.8, ["gap"])
    # B: same rows, B parameters
    rowsB = []
    for p in prep:
        it = p["item"]; idx = [k for k, d in enumerate(p["dets"]) if d["score"] >= 0.8]
        st = [{"label": p["dets"][k]["label"], "bbox": p["dets"][k]["bbox"]} for k in idx]
        item = {**it, "structures": st, "proposal_to_reference": E.match_proposals(st, it["structures"], 0.5)}
        sel = torch.tensor(idx, dtype=torch.long)
        with torch.no_grad():
            lp, lo = E.s3.ensemble_log_probs([models.slot(p["f"][sel], p["g"][sel])])
        row = {"item": item, "log_ptr": lp, "log_occ": lo, "log_fdi": models.classifier_log_probs(p["fc"][sel], p["g"][sel])}
        rowsB.append(E.scored_image(item, lib.ga.decode(row, PB, with_marginals=False)))
    out[sp["name"]] = {"gap_check": E.point(sc["gap"]), "no_gap_crf": E.point(rowsB), "gap_vs_nogap": E.paired(sc["gap"], rowsB), "detector": q}
    print(sp["name"], "gap", out[sp["name"]]["gap_check"], "nogap", out[sp["name"]]["no_gap_crf"], [round(x, 3) for x in out[sp["name"]]["gap_vs_nogap"]["diff_all_correct"]], out[sp["name"]]["gap_vs_nogap"]["mcnemar_a_only_b_only_p"], f"{time.time()-t0:.0f}s", flush=True)
json.dump(out, open("ana/detbox_nogap_" + "_".join(sorted(out)) + ".json", "w"), indent=1)
