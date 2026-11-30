"""Paired comparison of YOLO26m's own chart at the re-chosen threshold 0.1 (grid_ext.py) against the alignment end to end
(retrained structure detector, threshold 0.8) and the alignment with YOLO26m evidence (threshold 0.6). Post hoc."""
import sys, json, pickle; sys.path.insert(0, "ana"); sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
import yolo_evidence as Y
E = Y.E; out = {}
def items(name):
    sp = Y.SPECS[name]; return E.v2.load_images(sp["annotations"], **Y.models.slot_cfg.get("targets", {}))
def allc(s): return [im for im in s]
pool = {"y01": [], "gap": [], "new": [], "y03": []}
for name, key in (("test265", "test265"), ("doctor100", "doctor100"), ("karachi248", "karachi248")):
    d = pickle.load(open(f"ana/yolo_evidence_scored_{key}.pkl", "rb")); e_new, e_gap, e_yolo = d["e2e"]
    dets = E.load_detections(Path(f"{Y.U}/outputs/detector_charts/fdi_yolo26/{name}.json"))
    y01, _ = E.score_fdi_detector(items(name), dets, 0.1, 0.05)
    o = out[name] = {"yolo_t0.1": E.point(y01), "gap_vs_yolo_t0.1": E.paired(e_gap, y01), "gap_plus_yolo_vs_yolo_t0.1": E.paired(e_new, y01)}
    print(name, {k: (round(v["slot_accuracy"], 4), round(v["all_slots_correct_image_rate"], 4)) for k, v in [("y01", E.point(y01)), ("gap", E.point(e_gap)), ("new", E.point(e_new)), ("y03", E.point(e_yolo))]}, flush=True)
    for k, v in (("y01", y01), ("gap", e_gap), ("new", e_new), ("y03", e_yolo)): pool[k] += v
print("pooled", {k: (round(E.point(v)["slot_accuracy"], 4), round(E.point(v)["all_slots_correct_image_rate"], 4)) for k, v in pool.items()})
out["pooled"] = {"gap_vs_yolo_t0.1": E.paired(pool["gap"], pool["y01"]), "gap_plus_yolo_vs_yolo_t0.1": E.paired(pool["new"], pool["y01"])}
for k in ("gap_vs_yolo_t0.1", "gap_plus_yolo_vs_yolo_t0.1"):
    print(k, {n: {m: v for m, v in out[n][k].items() if "all" in m or "slot" in m} for n in ("test265", "doctor100", "karachi248", "pooled")})
json.dump(out, open("ana/yolo_t01_paired.json", "w"), indent=1, default=float)
