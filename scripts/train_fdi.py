"""Train contextual FDI head. Metrics use GT boxes, NOT end-to-end detection."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import torch
import yaml
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opg_radchart.datasets.fdi_coco import CocoFDIDataset
from opg_radchart.models.anatomy_decoder.learned import ContextualFDINet, decode_learned_fdi
from opg_radchart.models.anatomy_decoder.rule_based import FDI_SLOTS, decode_fdi_slots


def check_split_overlap(train, validation):
    for key in ("canonical_image_id", "leakage_group_id", "patient_id"):
        groups = [{r[0].get(key) for r in ds.records if r[0].get(key) is not None} for ds in (train, validation)]
        if groups[0] & groups[1]:
            raise ValueError(f"Training/validation overlap in {key}")


def evaluate(model, dataset, device, decoder_config, limit=None):
    model.eval()
    total = raw_correct = accepted = selective_correct = baseline_correct = exact = 0
    loss_sum = 0.0
    count = min(len(dataset), limit or len(dataset))
    for index in range(count):
        sample = dataset[index]
        targets = sample["targets"].to(device)
        with torch.inference_mode():
            logits = model(sample["crops"].to(device), sample["geometry"].to(device))
            loss_sum += float(F.cross_entropy(logits, targets, ignore_index=-100, reduction="sum"))
        known = targets >= 0
        raw_correct += int(((logits.argmax(-1) == targets) & known).sum())
        total += int(known.sum())
        image, annotations, labels = dataset.records[index]
        predictions = []
        for k, (a, p) in enumerate(zip(annotations, logits.softmax(-1).cpu().tolist())):
            x, y, w, h = a["bbox"]
            predictions.append({"index": k, "label": "tooth_instance", "centroid": [x + w/2, y + h/2],
                                "confidence": 1.0, "fdi_probabilities": p})
        assignments, _ = decode_learned_fdi(predictions, **decoder_config)
        baseline, _ = decode_fdi_slots(predictions, image["width"], image["height"])
        correct_this = 0
        for fdi, d in assignments.items():
            target = labels[d["index"]]
            if target >= 0:
                accepted += 1
                correct_this += int(FDI_SLOTS[target] == fdi)
        selective_correct += correct_this
        baseline_correct += sum(labels[d["index"]] >= 0 and FDI_SLOTS[labels[d["index"]]] == fdi
                                for fdi, d in baseline.items())
        exact += int(correct_this == int(known.sum()))
    return {"evaluation_scope": "ground_truth_structure_boxes_known_FDI_only",
            "images": count, "labeled_structures": total, "loss": loss_sum / max(total, 1),
            "raw_accuracy": raw_correct / max(total, 1),
            "baseline_correct_over_all": baseline_correct / max(total, 1),
            "selective_coverage": accepted / max(total, 1),
            "selective_accuracy": selective_correct / accepted if accepted else None,
            "selective_correct_over_all": selective_correct / max(total, 1),
            "all_known_labels_correct_image_fraction": exact / max(count, 1),
            "calibrated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/anatomy/contextual_fdi.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--smoke-test", action="store_true", help="Two real optimizer steps and two validation images, separate output")
    parser.add_argument("--no-pretrained", action="store_true", help="Offline architecture testing only")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.no_pretrained and not args.smoke_test:
        parser.error("--no-pretrained is restricted to smoke tests: the frozen encoder must be pretrained")
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if args.no_pretrained:
        config["model"]["pretrained"] = False
    root = ROOT / config["data"]["root"]
    files = [root / config["data"][f"{split}_annotations"] for split in ("train", "validation")]
    image_root = ROOT / config["data"].get("image_root", config["data"]["root"])
    train, validation = [CocoFDIDataset(path, image_root, config["model"]["image_size"]) for path in files]
    if not len(train) or not len(validation):
        raise ValueError("Both splits need explicitly supervised FDI structures")
    check_split_overlap(train, validation)
    print(f"train_images={len(train)} validation_images={len(validation)} frozen_encoder=True", flush=True)
    device = torch.device(args.device)
    model = ContextualFDINet(**config["model"]).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=config["training"]["learning_rate"], weight_decay=config["training"]["weight_decay"])
    epochs = 1 if args.smoke_test else (args.epochs or config["training"]["epochs"])
    if epochs < 1:
        raise ValueError("epochs must be positive")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    out = ROOT / config["training"]["checkpoint_dir"]
    if args.smoke_test:
        out = out / ("smoke" if args.no_pretrained else "smoke_pretrained")
    out.mkdir(parents=True, exist_ok=True)
    # Never overwrite another experiment. Use a new config/output directory to rerun.
    if (out / "latest.pt").exists():
        raise FileExistsError(f"Existing run at {out}; select a new checkpoint_dir")
    provenance = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        indices = list(range(len(train)))
        random.shuffle(indices)
        if args.smoke_test:
            indices = indices[:2]
        running = 0.0
        for step, index in enumerate(indices, 1):
            sample = train[index]
            optimizer.zero_grad(set_to_none=True)
            logits = model(sample["crops"].to(device), sample["geometry"].to(device))
            loss = F.cross_entropy(logits, sample["targets"].to(device), ignore_index=-100)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Non-finite FDI loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            running += float(loss.detach())
            if step == 1 or step % 100 == 0:
                print(f"epoch={epoch} image_step={step}/{len(indices)} loss={running/step:.6f}", flush=True)
        metrics = evaluate(model, validation, device, config["decoder"], 2 if args.smoke_test else None)
        scheduler.step()
        history.append({"epoch": epoch, "train_image_mean_loss": running / len(indices), **metrics})
        state = {"architecture": "contextual_fdi_v1", "fdi_slots": FDI_SLOTS, "epoch": epoch,
                 "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "config": config, "smoke_test": args.smoke_test, "annotation_sha256": provenance}
        torch.save(state, out / "latest.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(history[-1]), flush=True)
    print(f"output={out}", flush=True)


if __name__ == "__main__":
    main()
