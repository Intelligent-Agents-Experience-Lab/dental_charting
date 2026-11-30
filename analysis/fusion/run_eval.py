"""Run train_slot_chart.py --evaluate offline: the frozen DINOv2 encoder is loaded from a condition
checkpoint (identical weights, verified against the slot checkpoint's feature_tag) because the
Hugging Face download is blocked here. Evaluation code is unchanged."""
import sys, hashlib, torch, timm
U = "/mnt/user-data/uploads/Dental_Charting"
_create = timm.create_model
def offline_create(name, pretrained=False, **kw):           # weights are loaded explicitly below / by the scripts
    return _create(name, pretrained=False, **kw)
timm.create_model = offline_create

def dinov2_from_condition_checkpoint():
    state = torch.load(f"{U}/outputs/checkpoints/conditions/anatomical_graph_v1_heldout/full_seed20261023_propensity/latest.pt",
                       map_location="cpu", weights_only=False)["model"]
    enc = offline_create("vit_small_patch14_dinov2.lvd142m", num_classes=0, global_pool="token", img_size=224)
    sd = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    missing, unexpected = enc.load_state_dict(sd, strict=True), None
    return enc

if __name__ == "__main__":
    enc = dinov2_from_condition_checkpoint()
    d = hashlib.sha256()
    for n, t in enc.eval().state_dict().items():
        d.update(n.encode()); d.update(t.detach().cpu().contiguous().numpy().tobytes())
    tag = "vit_small_patch14_dinov2.lvd142m:" + d.hexdigest()
    slot = torch.load(f"{U}/outputs/checkpoints/anatomy/slot_chart_v1_heldout_cached_hash/latest.pt", map_location="cpu", weights_only=False)
    print("encoder tag   ", tag); print("slot ckpt tag ", slot["feature_tag"])
    assert tag == slot["feature_tag"], "encoder weights differ from those the slot model was trained on"
    print("ENCODER VERIFIED")
