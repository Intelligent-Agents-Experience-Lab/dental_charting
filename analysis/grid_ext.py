"""Sensitivity (added after review): extend two grids whose chosen value lay at the edge, choosing again on selection233
by the same rules. (1) YOLO26m-evidence beta beyond 4 (reference boxes). (2) Score threshold of the two 32-class FDI
detectors below 0.3 (their own boxes). The test sets were already seen, so these are not confirmatory."""
import sys, json; sys.path.insert(0, "ana"); sys.path.insert(0, ".")
import yolo_evidence as Y
E = Y.E; out = {}
# (1) beta
rows = Y.ref_rows_selection(); D = Y.yolo_dets("selection233")
Ls = [Y.log_yolo(r["item"]["structures"], D[int(r["item"]["image"]["id"])]) for r in rows]
B = [0, 1, 2, 4, 6, 8, 12, 16, 32]
ref = {b: E.point([Y.gap_scored(r, L, b) for r, L in zip(rows, Ls)]) for b in B}
beta = max(B, key=lambda b: (round(ref[b]["all_slots_correct_image_rate"], 6), round(ref[b]["slot_accuracy"], 6), -b))
out["beta"] = {"grid": B, "chosen": beta, "points": {str(b): {k: ref[b][k] for k in ("slot_accuracy", "all_slots_correct_image_rate")} for b in B}}
print("beta", {b: (round(v["slot_accuracy"], 4), round(v["all_slots_correct_image_rate"], 4)) for b, v in ref.items()}, "chosen", beta, flush=True)
# (2) FDI detector thresholds
G = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
U = Y.U
def items(name):
    sp = Y.SPECS[name]; it = E.v2.load_images(sp["annotations"], **Y.models.slot_cfg.get("targets", {}))
    return [i for i in it if i["fdi_state"] == "E"] if sp.get("require_state") else it
out["fdi"] = {}
for method in ("fdi_yolo26", "fdi_maskrcnn"):
    from pathlib import Path
    its = items("selection233"); dets = E.load_detections(Path(f"{U}/outputs/detector_charts/{method}/selection233.json"))
    grid = {t: E.point(E.score_fdi_detector(its, dets, t, 0.05)[0]) for t in G}
    t = E.choose(grid); o = out["fdi"][method] = {"chosen": t, "selection": {str(k): {m: v[m] for m in ("slot_accuracy", "all_slots_correct_image_rate")} for k, v in grid.items()}}
    print(method, {k: (round(v["slot_accuracy"], 4), round(v["all_slots_correct_image_rate"], 4)) for k, v in grid.items()}, "chosen", t, flush=True)
    for name in ("test265", "doctor100", "karachi248"):
        d = E.load_detections(Path(f"{U}/outputs/detector_charts/{method}/{name}.json")); its_t = items(name)
        o[name] = {str(tt): {m: E.point(E.score_fdi_detector(its_t, d, tt, 0.05)[0])[m] for m in ("slot_accuracy", "all_slots_correct_image_rate")} for tt in sorted({t, 0.3})}
        print(" ", name, o[name], flush=True)
json.dump(out, open("ana/grid_ext.json", "w"), indent=1)
