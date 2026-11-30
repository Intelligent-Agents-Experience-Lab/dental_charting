"""Train, evaluate and export the absence-aware slot-query chart model.

All modes share one evaluator (``opg_radchart.evaluation.chart_metrics``), so the
proposed model and both baselines are scored identically on the same images.

    # train (frozen DINOv2 features are cached once per image)
    python scripts/train_slot_chart.py --config configs/anatomy/slot_chart.yaml

    # evaluate a checkpoint and the two baselines on one annotation file
    python scripts/train_slot_chart.py --evaluate outputs/checkpoints/anatomy/slot_chart_v1/latest.pt \
        --annotations datasets/derived/fdi_head/v0.1.1/instances_validation.json \
        --fdi-checkpoint outputs/checkpoints/anatomy/contextual_fdi_v1/latest.pt

    # export slot predictions for risk control (partition=annotation file)
    python scripts/train_slot_chart.py --export outputs/checkpoints/anatomy/slot_chart_v1/latest.pt \
        --partition calibration=datasets/derived/calibration/instances_calibration.json \
        --partition test=datasets/derived/test/instances_test.json \
        --output outputs/slot_chart/predictions.json

Evaluation uses reference structure boxes (as the v1 FDI diagnostic did); pass
``--proposals`` to score detector proposals matched to the reference instead.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opg_radchart.datasets.common import STRUCTURE_LABELS  # noqa: E402
from opg_radchart.datasets.fdi_coco import prepare_fdi_inputs  # noqa: E402
from opg_radchart.evaluation.chart_metrics import chart_summary, ordering_violations  # noqa: E402
from opg_radchart.evaluation.integrity import assert_disjoint, IDENTITY_FIELDS  # noqa: E402
from opg_radchart.evaluation.proposal_matching import match_proposals  # noqa: E402
from opg_radchart.models.anatomy_decoder.rule_based import FDI_SLOTS, decode_fdi_slots  # noqa: E402
from opg_radchart.models.anatomy_decoder.slot_chart import (  # noqa: E402
    OCCUPANCY, SlotChartNet, build_slot_targets, decode_slot_chart, slot_chart_loss, slot_correctness,
)


# ----------------------------------------------------------------------------- data

def load_images(annotation_file: Path, fdi_state_overrides: dict | None = None, **target_options) -> list[dict]:
    """``fdi_state_overrides`` maps "dataset_name/source_subset" (or "dataset_name")
    to a corrected FDI supervision state, e.g. DENTEX diagnosis images that number
    only diseased teeth are positive-only (P), not exhaustive (E)."""
    overrides = fdi_state_overrides or {}
    payload = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
    categories = {a["id"]: a["name"] for a in payload["categories"]}
    by_image: dict[int, list] = {}
    for a in payload["annotations"]:
        name = categories[a["category_id"]]
        if name in STRUCTURE_LABELS and a.get("annotation_role", "primary") == "primary" and not a.get("iscrowd", 0):
            by_image.setdefault(a["image_id"], []).append({"label": name, "bbox": a["bbox"], "fdi": a.get("fdi")})
    images = []
    for image in payload["images"]:
        structures = by_image.get(image["id"], [])
        state = image.get("supervision", {}).get("fdi_slot", "N")
        key = f'{image.get("dataset_name")}/{image.get("source_subset")}'
        state = overrides.get(key, overrides.get(str(image.get("dataset_name")), state))
        # Correct historical releases as well as newly converted manifests.
        subset = str(image.get("source_subset", "")).replace("_", "-")
        if image.get("dataset_name") == "DENTEX" and ("disease" in subset or "diagnosis" in subset):
            state = "P"
        if not structures and not image.get("chart_complete_reference", False):
            # An empty annotation list alone is not evidence of edentulism.
            continue
        images.append({"image": image, "structures": structures, "fdi_state": state,
                       "targets": build_slot_targets(structures, state, **target_options)})
    return images


def attach_proposals(images, path, iou_threshold=0.5):
    """Use a detector-only COCO file, including an images entry for zero detections.

    Required: images [{id}], categories [{id,name}], annotations
    [{image_id,category_id,bbox:[x,y,w,h]}]. Apply detector score/NMS settings
    before export and freeze them before calibration. Reference labels are not
    passed to the model.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    category = {c["id"]: c["name"] for c in payload["categories"]}
    declared = [im["id"] for im in payload["images"]]
    if len(declared) != len(set(declared)):
        raise ValueError("Duplicate detector image IDs")
    by_image = {i: [] for i in declared}
    for annotation in payload["annotations"]:
        label = category[annotation["category_id"]]
        if annotation["image_id"] not in by_image:
            raise ValueError("Proposal annotation references an undeclared image")
        if label in STRUCTURE_LABELS:
            by_image[annotation["image_id"]].append({"label": label, "bbox": annotation["bbox"]})
    for item in images:
        image_id = item["image"]["id"]
        if image_id not in by_image:
            raise ValueError(f"Missing detector output for image {image_id}; include explicit zero-detection images")
        reference = item["structures"]
        item["structures"] = by_image[image_id]
        item["proposal_to_reference"] = match_proposals(item["structures"], reference, iou_threshold)
    return images


def image_metadata(image):
    return {"image_id": image["id"], "group": image.get("dataset_name", "unknown"),
            **{k: image[k] for k in IDENTITY_FIELDS if image.get(k) is not None}}


def score_records(records, item):
    if "proposal_to_reference" not in item:
        return slot_correctness(records, item["targets"])
    # -2 is an unmatched predicted structure: never equal to the null pointer.
    mapped = [{**r, "token": None if r["token"] is None else item["proposal_to_reference"].get(r["token"], -2)}
              for r in records]
    assessed = slot_correctness(mapped, item["targets"])
    return [{**a, "token": r["token"]} for a, r in zip(assessed, records)]


class FrozenFeatureCache:
    """Frozen-encoder crop features, cached by encoder, image bytes and boxes."""

    def __init__(self, backbone: str, image_root: Path, cache_dir: Path, image_size: int = 224,
                 device: str = "cpu", pretrained: bool = True, encoder=None):
        if encoder is None:
            import timm
            encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="token", img_size=image_size)
        self.encoder = encoder.to(device).eval().requires_grad_(False)
        cfg = getattr(encoder, "pretrained_cfg", {}) or {}
        self.mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406)), device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225)), device=device).view(1, 3, 1, 1)
        self.image_root, self.cache_dir, self.image_size, self.device = Path(image_root), Path(cache_dir), image_size, device
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._image_digests: dict[Path, tuple[int, int, str]] = {}
        self.tag = backbone + ("" if pretrained else ":random")
        # Feature caches must be bound to actual encoder weights, including
        # custom encoders and random smoke-test initialisations.
        digest = hashlib.sha256()
        for name, tensor in self.encoder.state_dict().items():
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        self.tag += ":" + digest.hexdigest()

    @torch.no_grad()
    def __call__(self, image: dict, boxes: list) -> tuple[torch.Tensor, torch.Tensor]:
        if not boxes:
            raise ValueError("Empty detections should use the slot model's null-only input path")
        path = self.image_root / image["file_name"]
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns)
        cached_digest = self._image_digests.get(path)
        if cached_digest is not None and cached_digest[:2] == signature:
            digest = cached_digest[2]
        else:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self._image_digests[path] = (*signature, digest)
        key = hashlib.sha256(json.dumps([self.tag, digest, boxes, self.image_size, "fdi_crop_0.15_v1"]).encode()).hexdigest()
        target = self.cache_dir / f"{key}.pt"
        if target.exists():
            cached = torch.load(target, map_location="cpu", weights_only=True)
            return cached["features"], cached["geometry"]
        with Image.open(path) as opened:
            crops, geometry = prepare_fdi_inputs(opened.convert("RGB"), boxes, self.image_size)
        feats = torch.cat([self.encoder(((c.to(self.device)) - self.mean) / self.std).cpu() for c in crops.split(8)])
        tmp = target.with_suffix(".tmp")
        torch.save({"features": feats, "geometry": geometry}, tmp)
        tmp.replace(target)
        return feats, geometry


# ------------------------------------------------------------------------- scoring

def _centroids(structures):
    return [s["bbox"][0] + s["bbox"][2] / 2 for s in structures]


def score_slot_model(model, images, features, device) -> list[dict]:
    model.eval()
    out = []
    with torch.no_grad():
        for item in images:
            if item["structures"]:
                f, g = features(item["image"], [s["bbox"] for s in item["structures"]])
            else:
                f, g = torch.empty(0, model.visual.in_features), torch.empty(0, 4)
            records = decode_slot_chart(model(f.to(device), g.to(device)))
            slots = score_records(records, item)
            xs = _centroids(item["structures"])
            order = ordering_violations({r["fdi"]: xs[r["token"]] for r in records if r["token"] is not None})
            out.append({**image_metadata(item["image"]),
                        "slots": slots, "ordering": order})
    return out


def _baseline_records(assignments: dict, structures: list, score_key: str | None) -> list[dict]:
    """Legacy decoders never assert absence: unassigned slots are 'unknown'."""
    index = {id(s): k for k, s in enumerate(structures)}
    records = []
    for fdi in FDI_SLOTS:
        det = assignments.get(fdi)
        if det is None:
            records.append({"fdi": fdi, "token": None, "occupancy": "unknown", "score": 0.0})
            continue
        k = det["index"]
        label = structures[k]["label"]
        occupancy = {"tooth_instance": "natural"}.get(label, label)
        records.append({"fdi": fdi, "token": k, "occupancy": occupancy if occupancy in OCCUPANCY else "natural",
                        "score": float(det.get(score_key, 1.0)) if score_key else 1.0})
    return records


def _baseline_correctness(records, targets):
    out = []
    for j, rec in enumerate(records):
        ptr, occ = int(targets["pointer"][j]), int(targets["occupancy"][j])
        assessable = ptr >= 0 and occ >= 0
        if rec["occupancy"] == "unknown":
            correct = False
        else:
            correct = assessable and ptr == rec["token"] + 1 and OCCUPANCY.index(rec["occupancy"]) == occ
        out.append({**rec, "assessable": bool(assessable), "correct": bool(correct),
                    "reference_absent": bool(assessable and ptr == 0)})
    return out


def score_geometry_baseline(images) -> list[dict]:
    out = []
    for item in images:
        dets = [{"index": k, "label": s["label"], "centroid": [s["bbox"][0] + s["bbox"][2] / 2, s["bbox"][1] + s["bbox"][3] / 2]}
                for k, s in enumerate(item["structures"])]
        assignments, _ = decode_fdi_slots(dets, item["image"]["width"], item["image"]["height"])
        records = _baseline_records(assignments, item["structures"], None)
        xs = _centroids(item["structures"])
        out.append({**image_metadata(item["image"]),
                    "slots": score_records(records, item),
                    "ordering": ordering_violations({r["fdi"]: xs[r["token"]] for r in records if r["token"] is not None})})
    return out


def score_learned_fdi_baseline(images, checkpoint: Path, image_root: Path, device) -> list[dict]:
    from opg_radchart.models.anatomy_decoder.learned import ContextualFDINet, decode_learned_fdi
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("smoke_test"):
        raise ValueError("Smoke FDI checkpoints are not valid baselines")
    cfg = dict(state["config"]["model"])
    model = ContextualFDINet(**cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    out = []
    with torch.no_grad():
        for item in images:
            probs = []
            if item["structures"]:
                with Image.open(image_root / item["image"]["file_name"]) as opened:
                    crops, geometry = prepare_fdi_inputs(opened.convert("RGB"), [s["bbox"] for s in item["structures"]], cfg.get("image_size", 224))
                probs = model(crops.to(device), geometry.to(device)).softmax(-1).cpu().tolist()
            dets = [{"index": k, "label": s["label"], "centroid": [s["bbox"][0] + s["bbox"][2] / 2, s["bbox"][1] + s["bbox"][3] / 2],
                     "fdi_probabilities": p} for k, (s, p) in enumerate(zip(item["structures"], probs))]
            assignments, _ = decode_learned_fdi(dets, **state["config"].get("decoder", {}))
            records = _baseline_records(assignments, item["structures"], "fdi_confidence")
            xs = _centroids(item["structures"])
            out.append({**image_metadata(item["image"]),
                        "slots": score_records(records, item),
                        "ordering": ordering_violations({r["fdi"]: xs[r["token"]] for r in records if r["token"] is not None})})
    return out


def summarise(scored, resamples):
    by_group = {}
    for g in sorted({s["group"] for s in scored}):
        subset = [s for s in scored if s["group"] == g]
        if any(sl["assessable"] for s in subset for sl in s["slots"]):
            by_group[g] = chart_summary(subset, resamples)
    return {"overall": chart_summary(scored, resamples), "by_source": by_group}


# ---------------------------------------------------------------------------- train

def train(config, args):
    seed = config["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    data, model_cfg, tr = config["data"], config["model"], config["training"]
    device = args.device
    features = FrozenFeatureCache(model_cfg["backbone"], ROOT / data["image_root"], ROOT / tr["feature_cache"],
                                  model_cfg["image_size"], device, pretrained=not args.no_pretrained)
    targets_cfg = config.get("targets", {})
    train_images = load_images(ROOT / data["root"] / data["train_annotations"], **targets_cfg)
    # Evaluation targets keep the same absence rule; weights do not affect scoring.
    val_images = load_images(ROOT / data["root"] / data["validation_annotations"], **targets_cfg)
    assert_disjoint({"training": [i["image"] for i in train_images],
                     "model_selection": [i["image"] for i in val_images]})
    train_images = [i for i in train_images if (i["targets"]["weight"] > 0).any()]
    if args.smoke_test:
        train_images, val_images = train_images[:2], val_images[:2]
    out = ROOT / tr["checkpoint_dir"] / ("smoke" if args.smoke_test else "")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "latest.pt").exists():
        raise FileExistsError(f"Existing run at {out}; choose a new checkpoint_dir")
    probe_item = next((i for i in train_images if i["structures"]), None)
    if probe_item is None:
        raise ValueError("Training requires at least one image with structure annotations")
    probe, _ = features(probe_item["image"], [s["bbox"] for s in probe_item["structures"]])
    model = SlotChartNet(probe.shape[1], **model_cfg["head"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr["learning_rate"], weight_decay=tr["weight_decay"])
    epochs = 1 if args.smoke_test else tr["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    provenance = {k: hashlib.sha256((ROOT / data["root"] / data[k]).read_bytes()).hexdigest()
                  for k in ("train_annotations", "validation_annotations")}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_images)
        running, began = 0.0, time.monotonic()
        for step, item in enumerate(train_images, 1):
            if item["structures"]:
                f, g = features(item["image"], [s["bbox"] for s in item["structures"]])
            else:
                f, g = torch.empty(0, probe.shape[1]), torch.empty(0, 4)
            loss = slot_chart_loss(model(f.to(device), g.to(device)), item["targets"], tr.get("occupancy_weight", 1.0))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite slot-chart loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach())
            if step == 1 or step % 200 == 0:
                print(json.dumps({"epoch": epoch, "step": step, "of": len(train_images), "loss": running / step}), flush=True)
        scheduler.step()
        summary = summarise(score_slot_model(model, val_images, features, device), 200 if args.smoke_test else tr.get("bootstrap", 1000))
        history.append({"epoch": epoch, "train_loss": running / len(train_images), "seconds": time.monotonic() - began,
                        "validation": summary["overall"]})
        torch.save({"architecture": "slot_chart_v1", "occupancy": OCCUPANCY, "fdi_slots": FDI_SLOTS,
                    "feature_dim": probe.shape[1], "epoch": epoch, "model": model.state_dict(),
                    "config": config, "smoke_test": args.smoke_test, "annotation_sha256": provenance,
                    "feature_tag": features.tag}, out / "latest.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps({"epoch": epoch, "slot_accuracy": summary["overall"]["slot_accuracy"]["estimate"],
                          "all_correct": summary["overall"]["all_slots_correct_image_rate"]["estimate"]}), flush=True)
    print(f"output={out}")


def load_slot_model(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("smoke_test"):
        raise ValueError("Smoke checkpoints cannot be evaluated or exported")
    model = SlotChartNet(state["feature_dim"], **state["config"]["model"]["head"]).to(device)
    model.load_state_dict(state["model"])
    return model, state["config"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/anatomy/slot_chart.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true", help="architecture smoke tests only")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--evaluate", type=Path, help="slot-chart checkpoint to evaluate")
    parser.add_argument("--annotations", type=Path, help="annotation file for --evaluate")
    parser.add_argument("--proposals", type=Path, help="Detector-only COCO boxes for --evaluate (includes zero-detection images)")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--fdi-checkpoint", type=Path, help="also score the legacy learned FDI head")
    parser.add_argument("--export", type=Path, help="slot-chart checkpoint to export predictions from")
    parser.add_argument("--partition", action="append", default=[], help="name=annotation_file (export)")
    parser.add_argument("--partition-proposals", action="append", default=[], help="name=detector_COCO_file (export)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.no_pretrained and not args.smoke_test:
        parser.error("--no-pretrained is restricted to smoke tests")
    if not (args.evaluate or args.export):
        return train(config, args)
    checkpoint = args.evaluate or args.export
    model, ckpt_config = load_slot_model(checkpoint, args.device)
    m = ckpt_config["model"]
    features = FrozenFeatureCache(m["backbone"], ROOT / ckpt_config["data"]["image_root"],
                                  ROOT / ckpt_config["training"]["feature_cache"], m["image_size"], args.device)
    if args.evaluate:
        if not args.annotations:
            parser.error("--evaluate needs --annotations")
        images = load_images(args.annotations, **ckpt_config.get("targets", {}))
        if args.proposals:
            attach_proposals(images, args.proposals, args.iou_threshold)
        result = {"annotations": str(args.annotations),
                  "evaluation_boxes": "detector_proposals" if args.proposals else "reference_structures",
                  "proposal_file": str(args.proposals) if args.proposals else None,
                  "matching_iou": args.iou_threshold if args.proposals else None,
                  "slot_chart": summarise(score_slot_model(model, images, features, args.device), 2000),
                  "geometry_rule_baseline": summarise(score_geometry_baseline(images), 2000)}
        if args.fdi_checkpoint:
            result["learned_fdi_baseline"] = summarise(
                score_learned_fdi_baseline(images, args.fdi_checkpoint, ROOT / ckpt_config["data"]["image_root"], args.device), 2000)
        output = args.output or ROOT / "outputs/metrics/anatomy/slot_chart_evaluation.json"
    else:
        exported = []
        partition_items = {}
        proposals = dict(spec.split("=", 1) for spec in args.partition_proposals)
        for spec in args.partition:
            name, path = spec.split("=", 1)
            if name not in {"calibration", "test"}:
                parser.error("partition names must be calibration or test")
            if name in partition_items:
                parser.error("Each partition must be supplied exactly once")
            partition_items[name] = load_images(Path(path), **ckpt_config.get("targets", {}))
        if set(partition_items) != {"calibration", "test"}:
            parser.error("Export requires both calibration and test")
        if proposals and set(proposals) != set(partition_items):
            parser.error("Supply proposals for both partitions, or neither")
        partitions = {name: [i["image"] for i in items] for name, items in partition_items.items()}
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        for key, role in (("train_annotations", "training"), ("validation_annotations", "model_selection")):
            path = ROOT / ckpt_config["data"]["root"] / ckpt_config["data"][key]
            raw = path.read_bytes()
            if saved.get("annotation_sha256", {}).get(key) != hashlib.sha256(raw).hexdigest():
                raise ValueError(f"Cannot verify checkpoint {role} manifest hash")
            partitions[role] = json.loads(raw)["images"]
        audit = assert_disjoint(partitions)
        for name, images in partition_items.items():
            if proposals:
                attach_proposals(images, proposals[name], args.iou_threshold)
            for item, row in zip(images, score_slot_model(model, images, features, args.device)):
                # structure_boxes/token/ordering let figures redraw the assignment (fig11_examples.py).
                exported.append({**{k: v for k, v in row.items() if k not in {"slots", "ordering"}}, "partition": name,
                                 "file_name": item["image"].get("file_name"),
                                 "structure_boxes": [s["bbox"] for s in item["structures"]],
                                 "ordering": row["ordering"],
                                 "slots": [{"fdi": s["fdi"], "score": s["score"], "correct": s["correct"],
                                            "assessable": s["assessable"], "occupancy": s["occupancy"],
                                            "token": s.get("token")} for s in row["slots"]]})
        result = {"checkpoint": str(checkpoint), "images": exported, "identity_audit": audit,
                  "evaluation_boxes": "detector_proposals" if proposals else "reference_structures",
                  "endpoint_scope": "structure_assignment_and_occupancy_only",
                  "provenance_note": "Slot-head manifests checked; detector and other upstream training must be audited separately"}
        output = args.output or ROOT / "outputs/slot_chart/predictions.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
