"""Exploratory (not in the protocol): YOLO26m's own chart on InReDD at threshold 0.1, the value re-chosen on the
selection set on a wider grid (grid_ext.py), paired against the frozen end-to-end results."""
import sys, json, pickle; sys.path.insert(0, "ana"); sys.path.insert(0, ".")
import yolo_evidence as Y
E = Y.E
ANN = "/home/claude/work/ev/repo/datasets/derived/inredd_pan924/v1/instances_all.json"
YD = "/mnt/user-data/uploads/Dental_Charting/outputs/detector_charts/fdi_yolo26_full/inredd924.json"
S = pickle.load(open("results/inredd/scored.pkl", "rb"))
items = E.v2.load_images(ANN, **Y.models.slot_cfg.get("targets", {}))
y01, _ = E.score_fdi_detector(items, E.load_detections(Y.Path(YD) if hasattr(Y, "Path") else __import__("pathlib").Path(YD)), 0.1, 0.05)
out = {"yolo_t0.1": E.point(y01), "C_vs_yolo_t0.1": E.paired(S["end"]["C"], y01), "CYOLO_vs_yolo_t0.1": E.paired(S["end"]["C+YOLO"], y01)}
print(json.dumps(out, indent=0, default=float))
json.dump(out, open("results/inredd/exploratory_yolo_t01.json", "w"), indent=1, default=float)
