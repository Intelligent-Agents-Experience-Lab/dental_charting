"""Per image: slot-model (v2) log-probs and FDI-head (appearance) class probabilities per structure.
Saved for validation, internal test (265) and the doctor set, so fusion settings can be chosen on
validation and applied once to the test sets."""
import sys, json, torch, pickle
from pathlib import Path
sys.path.insert(0, sys.argv[1]); import run_eval
REPO = Path(sys.argv[2]); sys.path.insert(0, str(REPO/"scripts")); sys.path.insert(0, str(REPO/"src"))
import train_slot_chart as v2
from PIL import Image
from opg_radchart.datasets.fdi_coco import prepare_fdi_inputs
from opg_radchart.models.anatomy_decoder.learned import ContextualFDINet
from opg_radchart.models.anatomy_decoder.slot_chart_v3 import ensemble_log_probs
U = run_eval.U
enc = run_eval.dinov2_from_condition_checkpoint()
slot, cfg = v2.load_slot_model(f"{U}/outputs/checkpoints/anatomy/slot_chart_v1_heldout_cached_hash/latest.pt", "cpu"); slot.eval()
cache = v2.FrozenFeatureCache(cfg["model"]["backbone"], REPO/cfg["data"]["image_root"], REPO/cfg["training"]["feature_cache"], 224, "cpu", encoder=enc)
st = torch.load(f"{U}/outputs/checkpoints/anatomy/contextual_fdi_v1_heldout/latest.pt", map_location="cpu", weights_only=False)
fcfg = dict(st["config"]["model"]); fdi = ContextualFDINet(**fcfg); fdi.load_state_dict(st["model"]); fdi.eval()
sets = {"validation": REPO/"datasets/derived/fdi_head/heldout_v0.1.1/instances_validation.json",
        "test265": Path(f"{U}/datasets/derived/test_sets/v1/instances_test_chart.json"),
        "doctor100": REPO/"datasets/doctor/instances_doctor.json"}
for name, path in sets.items():
    items = v2.load_images(path, **cfg.get("targets", {}))
    rows = []
    with torch.no_grad():
        for it in items:
            boxes = [s["bbox"] for s in it["structures"]]
            if boxes:
                f, g = cache(it["image"], boxes)
                with Image.open(REPO/cfg["data"]["image_root"]/it["image"]["file_name"]) as im:
                    crops, geo = prepare_fdi_inputs(im.convert("RGB"), boxes, fcfg.get("image_size", 224))
                p_fdi = fdi(crops, geo).log_softmax(-1)
            else:
                f, g = torch.empty(0, 384), torch.empty(0, 4); p_fdi = torch.empty(0, 32)
            lp, lo = ensemble_log_probs([slot(f, g)])
            rows.append({"item": it, "log_ptr": lp, "log_occ": lo, "log_fdi": p_fdi})
    pickle.dump(rows, open(f"{sys.argv[1]}/fusion_{name}.pkl", "wb"))
    print(name, len(rows), flush=True)
