"""CPU cost per radiograph of each stage (internal test, first 20 images, reference boxes)."""
import sys, time, json, tempfile; sys.path.insert(0, "ana"); sys.path.insert(0, "."); sys.path.insert(0, "repo/scripts")
import torch, numpy as np, platform
import run_eval, lib
import evaluate_detector_charts as E
torch.set_num_threads(2)
U = "/mnt/user-data/uploads/Dental_Charting"
cfg = {"feature_cache": tempfile.mkdtemp(dir="ana"),
       "models": {"slot_checkpoint": f"{U}/outputs/checkpoints/anatomy/slot_chart_v1_heldout_cached_hash/latest.pt",
                  "fdi_checkpoint": f"{U}/outputs/checkpoints/anatomy/contextual_fdi_v1_heldout/latest.pt",
                  "gap_params": str(lib.W / "gap_alignment_params.pt"), "encoder": "condition_checkpoint",
                  "condition_checkpoint": f"{U}/outputs/checkpoints/conditions/anatomical_graph_v1_heldout/full_seed20261023_propensity/latest.pt"}}
models = E.Models(cfg, "cpu")
rows = lib.rows("test265")[:20]
cache, _ = models.feature_cache(lib.REPO / "datasets/derived/unified_coco/v0.1.0")
T = {"encoder": [], "slot": [], "classifier_head": [], "alignment_viterbi": [], "alignment_with_marginals": [], "n_boxes": []}
for r in rows:
    it = r["item"]; boxes = [s["bbox"] for s in it["structures"]]
    t = time.perf_counter(); f, g = cache(it["image"], boxes); T["encoder"].append(time.perf_counter() - t)
    with torch.no_grad():
        t = time.perf_counter(); out = models.slot(f, g); T["slot"].append(time.perf_counter() - t)
        t = time.perf_counter(); models.classifier_log_probs(f, g); T["classifier_head"].append(time.perf_counter() - t)
    t = time.perf_counter(); lib.ga.decode(r, lib.P, with_marginals=False); T["alignment_viterbi"].append(time.perf_counter() - t)
    t = time.perf_counter(); lib.ga.decode(r, lib.P); T["alignment_with_marginals"].append(time.perf_counter() - t)
    T["n_boxes"].append(len(boxes))
res = {k: {"mean": float(np.mean(v)), "median": float(np.median(v))} for k, v in T.items()}
res["hardware"] = f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} threads, PyTorch {torch.__version__}"
res["params"] = {"slot_head": sum(p.numel() for p in models.slot.parameters()),
                 "classifier_head": sum(p.numel() for n, p in models.fdi.named_parameters() if not n.startswith("encoder.")),
                 "encoder": sum(p.numel() for p in models.fdi.encoder.parameters())}
json.dump(res, open("ana/timing.json", "w"), indent=1); print(json.dumps(res, indent=1))
