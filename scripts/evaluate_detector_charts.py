"""Score every chart method end to end on detector boxes instead of reference boxes.

Two stages, run in this order (see configs/anatomy/detector_chart_evaluation.yaml):

  select  On the selection set only, score each method at every detector score threshold in GRID and
          pick, per method, the threshold with the best all-slots-correct rate (ties: slot accuracy, then
          the higher threshold). Writes <output_dir>/selection.json. The selection set is the 233 fully
          numbered radiographs of the detector's own held-out calibration split: disjoint by leakage group
          from the detector training set, the chart-model training and validation partitions and every
          test set. (The chart validation partition is not used: all 315 of its images are in the
          detector's training set, so detector boxes there are optimistic.)
  final   Reads selection.json, scores each test set once at the selected thresholds and writes
          <output_dir>/final.json and final.csv. Nothing is chosen in this stage. A threshold grid is also
          written for the test sets, marked as a sensitivity analysis.

Methods on boxes from the structure detector (Mask R-CNN, 5 structure classes):
  geometry_rule_baseline, learned_fdi_baseline, slot_chart (v2), fused (beta 1.5, gamma 8), gap (frozen CRF)
Published-style numbering baselines (their own detectors; optional, run when the detection file exists):
  fdi_maskrcnn (32 FDI classes), fdi_yolo26 (32 FDI classes)

Fixed before any scoring: class-agnostic NMS at IoU 0.7 on every detector output, IoU 0.5 for matching a
detection to a reference structure, threshold grid 0.3..0.8. A reference tooth the detector misses makes its
slot wrong; a spurious detection placed in a reference-absent slot makes that slot wrong.

    python scripts/evaluate_detector_charts.py --config configs/anatomy/detector_chart_evaluation.yaml --stage select
    python scripts/evaluate_detector_charts.py --config configs/anatomy/detector_chart_evaluation.yaml --stage final
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import train_slot_chart as v2  # noqa: E402
from opg_radchart.datasets.common import STRUCTURE_LABELS  # noqa: E402
from opg_radchart.evaluation.chart_metrics import chart_summary, ordering_violations  # noqa: E402
from opg_radchart.evaluation.proposal_matching import match_proposals  # noqa: E402
from opg_radchart.models.anatomy_decoder import gap_alignment as ga  # noqa: E402
from opg_radchart.models.anatomy_decoder import slot_chart_v3 as s3  # noqa: E402
from opg_radchart.models.anatomy_decoder.learned import ContextualFDINet, decode_learned_fdi  # noqa: E402
from opg_radchart.models.anatomy_decoder.rule_based import FDI_SLOTS  # noqa: E402

GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
NMS_IOU = 0.7
MATCH_IOU = 0.5
STRUCTURE_METHODS = ["geometry_rule_baseline", "learned_fdi_baseline", "slot_chart", "fused", "gap"]
FDI_DETECTOR_METHODS = ["fdi_maskrcnn", "fdi_yolo26"]
PRIMARY = "gap"
SUMMARY_KEYS = ("slot_accuracy", "all_slots_correct_image_rate", "false_absent_per_image", "false_present_per_image",
                "wrong_number_or_state_per_image", "ordering_violation_image_rate")


# ----------------------------------------------------------------------------------------- detections

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_detections(path: Path) -> dict[int, list[dict]]:
    """COCO detector file -> {image_id: [{label, score, bbox(xywh)}]}; every image must be declared."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    names = {int(c["id"]): c["name"] for c in payload["categories"]}
    out = {int(im["id"]): [] for im in payload["images"]}
    for a in payload["annotations"]:
        if int(a["image_id"]) not in out:
            raise ValueError(f"{path}: detection for undeclared image {a['image_id']}")
        out[int(a["image_id"])].append({"label": names[int(a["category_id"])], "score": float(a["score"]),
                                        "bbox": [float(v) for v in a["bbox"]]})
    return out


def nms(dets: list[dict], iou: float = NMS_IOU) -> list[dict]:
    """Class-agnostic greedy NMS, highest score first. Because it is greedy by score, applying a score
    threshold afterwards gives the same boxes as thresholding first, so features are computed once."""
    dets = sorted((d for d in dets if d["bbox"][2] > 0 and d["bbox"][3] > 0), key=lambda d: -d["score"])
    kept: list[dict] = []
    for d in dets:
        x, y, w, h = d["bbox"]
        ok = True
        for k in kept:
            X, Y, W, H = k["bbox"]
            iw = max(0.0, min(x + w, X + W) - max(x, X))
            ih = max(0.0, min(y + h, Y + H) - max(y, Y))
            inter = iw * ih
            if inter / (w * h + W * H - inter) > iou:
                ok = False
                break
        if ok:
            kept.append(d)
    return kept


# ----------------------------------------------------------------------------------------- scoring

def scored_image(item: dict, records: list[dict]) -> dict:
    xs = v2._centroids(item["structures"])
    return {**v2.image_metadata(item["image"]), "slots": v2.score_records(records, item),
            "ordering": ordering_violations({r["fdi"]: xs[r["token"]] for r in records if r["token"] is not None})}


def point(scored: list[dict]) -> dict:
    """Point estimates (no bootstrap) for threshold selection."""
    n_ok = n_as = 0
    complete = all_ok = 0
    for img in scored:
        a = [s for s in img["slots"] if s["assessable"]]
        n_as += len(a)
        n_ok += sum(s["correct"] for s in a)
        if len(a) == 32:
            complete += 1
            all_ok += all(s["correct"] for s in a)
    return {"slot_accuracy": n_ok / max(n_as, 1), "all_slots_correct_image_rate": all_ok / max(complete, 1),
            "n_images": len(scored), "n_complete": complete}


def summary(scored: list[dict], resamples: int = 2000) -> dict:
    s = chart_summary(scored, resamples)
    return {k: {m: round(float(s[k][m]), 4) for m in ("estimate", "ci_low", "ci_high")} for k in SUMMARY_KEYS if k in s}


def paired(a: list[dict], b: list[dict], seed: int = 20261103, resamples: int = 5000) -> dict:
    """Method a minus method b on the same images: image bootstrap and exact McNemar on complete images."""
    def per(imgs):
        rows = []
        for img in imgs:
            s = [x for x in img["slots"] if x["assessable"]]
            rows.append((len(s), sum(x["correct"] for x in s), len(s) == 32))
        return np.array(rows, float)
    A, B = per(a), per(b)
    comp = A[:, 2] == 1
    a_all, b_all = A[:, 1] == A[:, 0], B[:, 1] == B[:, 0]
    rng = np.random.default_rng(seed)
    n = len(A)
    da, dc = [], []
    for _ in range(resamples):
        k = rng.integers(0, n, n)
        da.append(A[k, 1].sum() / max(A[k, 0].sum(), 1) - B[k, 1].sum() / max(B[k, 0].sum(), 1))
        c = comp[k]
        if c.any():
            dc.append(a_all[k][c].mean() - b_all[k][c].mean())
    only_a, only_b = int((a_all & ~b_all)[comp].sum()), int((~a_all & b_all)[comp].sum())
    m = only_a + only_b
    p = min(1.0, 2 * sum(comb(m, i) for i in range(min(only_a, only_b) + 1)) / 2 ** m) if m else 1.0
    return {"diff_slot_accuracy": [float(A[:, 1].sum() / A[:, 0].sum() - B[:, 1].sum() / B[:, 0].sum()),
                                   float(np.quantile(da, .025)), float(np.quantile(da, .975))],
            "diff_all_correct": [float(a_all[comp].mean() - b_all[comp].mean()),
                                 float(np.quantile(dc, .025)), float(np.quantile(dc, .975))],
            "mcnemar_a_only_b_only_p": [only_a, only_b, p], "n_complete": int(comp.sum())}


def detection_quality(pairs: list[tuple[list, list]]) -> dict:
    """pairs: (detections kept, reference structures) per image; matching at MATCH_IOU."""
    tp = n_det = n_ref = 0
    for dets, ref in pairs:
        tp += len(match_proposals(dets, ref, MATCH_IOU)) if dets and ref else 0
        n_det += len(dets)
        n_ref += len(ref)
    return {"recall": tp / max(n_ref, 1), "precision": tp / max(n_det, 1), "detections_per_image": n_det / max(len(pairs), 1)}


def fdi_detector_records(dets: list[dict]) -> tuple[list[dict], list[dict]]:
    """Published-style chart from a 32-class FDI detector: highest-scoring detection per class, one detection
    per slot (greedy by score, after NMS); a class with no detection is charted absent; every detection
    is a natural tooth (these detectors have no implant/pontic/root states)."""
    structures, by_slot = [], {}
    for d in sorted(dets, key=lambda d: -d["score"]):
        fdi = int(str(d["label"]).replace("fdi_", ""))
        if fdi in FDI_SLOTS and fdi not in by_slot:
            by_slot[fdi] = (len(structures), d["score"])
            structures.append({"label": "tooth_instance", "bbox": d["bbox"]})
    records = []
    for fdi in FDI_SLOTS:
        if fdi in by_slot:
            k, score = by_slot[fdi]
            records.append({"fdi": fdi, "token": k, "occupancy": "natural", "score": float(score)})
        else:
            records.append({"fdi": fdi, "token": None, "occupancy": "absent", "score": 1.0})
    return structures, records


# ----------------------------------------------------------------------------------------- models

class Models:
    def __init__(self, cfg: dict, device: str):
        self.device = device
        m = cfg["models"]
        self.slot, self.slot_cfg = v2.load_slot_model(ROOT / m["slot_checkpoint"], device)
        self.slot.eval()
        state = torch.load(ROOT / m["fdi_checkpoint"], map_location="cpu", weights_only=False)
        self.fdi_cfg = dict(state["config"]["model"])
        self.fdi_decoder = state["config"].get("decoder", {})
        build = {**self.fdi_cfg, "pretrained": False}
        self.fdi = ContextualFDINet(**build)
        self.fdi.load_state_dict(state["model"])
        self.fdi.to(device).eval()
        frozen = torch.load(ROOT / m["gap_params"], map_location="cpu", weights_only=False)
        self.gap_params, self.gap_floor, self.gap_variant = frozen["params"], frozen["floor"], frozen["variant"]
        ga.FLOOR = self.gap_floor
        self.encoder = None
        if m.get("encoder", "timm") == "condition_checkpoint":
            self.encoder = encoder_from_condition_checkpoint(ROOT / m["condition_checkpoint"])
        self.cache_dir = cfg.get("feature_cache", "outputs/slot_chart_features/detector_boxes")
        self.provenance = {k: str(v) for k, v in m.items()}
        self.provenance["gap_variant"] = self.gap_variant

    def feature_cache(self, image_root: Path):
        backbone = self.slot_cfg["model"]["backbone"]
        cache = v2.FrozenFeatureCache(backbone, image_root, ROOT / self.cache_dir, 224, self.device, encoder=self.encoder)
        if self.encoder is None:
            self.encoder = cache.encoder
        same = (torch.equal(cache.mean.cpu().flatten(), self.fdi.mean.cpu().flatten())
                and torch.equal(cache.std.cpu().flatten(), self.fdi.std.cpu().flatten())
                and all(torch.equal(a.cpu(), b.cpu()) for a, b in
                        zip(cache.encoder.state_dict().values(), self.fdi.encoder.state_dict().values())))
        return cache, same

    @torch.no_grad()
    def classifier_log_probs(self, features: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        """ContextualFDINet.forward without the frozen encoder (features computed once per image)."""
        if not len(features):
            return torch.empty(0, 32)
        tokens = self.fdi.visual(features.to(self.device))
        if self.fdi.use_geometry:
            tokens = tokens + self.fdi.geometry(geometry.to(self.device))
        return self.fdi.classifier(self.fdi.context(tokens.unsqueeze(0)).squeeze(0)).log_softmax(-1).cpu()


def encoder_from_condition_checkpoint(path: Path):
    """Offline alternative: the DINOv2 ViT-S/14 weights stored in the condition checkpoint (identical frozen
    weights; the feature-cache key includes the weight hash, so a mismatch can never reuse cached features)."""
    import timm
    state = torch.load(path, map_location="cpu", weights_only=False)["model"]
    enc = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=False, num_classes=0,
                            global_pool="token", img_size=224)
    enc.load_state_dict({k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}, strict=True)
    return enc


# ----------------------------------------------------------------------------------------- per set

def prepare_set(spec: dict, models: Models, min_score: float) -> list[dict]:
    """Load references and structure detections; compute frozen features once per image (all boxes >= min)."""
    items = v2.load_images(ROOT / spec["annotations"], **models.slot_cfg.get("targets", {}))
    if spec.get("require_state"):
        items = [it for it in items if it["fdi_state"] == spec["require_state"]]
    if spec.get("limit"):                                            # smoke tests only
        items = items[: int(spec["limit"])]
    image_root = ROOT / spec.get("image_root", ".")
    dets = load_detections(ROOT / spec["structure_detections"])
    cache, same = models.feature_cache(image_root)
    prepared = []
    for n, it in enumerate(items, 1):
        image_id = int(it["image"]["id"])
        if image_id not in dets:
            raise ValueError(f"{spec['name']}: no detector output for image {image_id}")
        boxes = nms([d for d in dets[image_id] if d["label"] in STRUCTURE_LABELS and d["score"] >= min_score])
        if boxes:
            f, g = cache(it["image"], [d["bbox"] for d in boxes])
            if same:
                fc = f
            else:
                from PIL import Image
                from opg_radchart.datasets.fdi_coco import prepare_fdi_inputs
                with Image.open(image_root / it["image"]["file_name"]) as im:
                    crops, _ = prepare_fdi_inputs(im.convert("RGB"), [d["bbox"] for d in boxes],
                                                  models.fdi_cfg.get("image_size", 224))
                with torch.no_grad():
                    fc = torch.cat([models.fdi.encoder(((c.to(models.device)) - models.fdi.mean) / models.fdi.std).cpu()
                                    for c in crops.split(8)])
        else:
            f = fc = torch.empty(0, 384)
            g = torch.empty(0, 4)
        prepared.append({"item": it, "dets": boxes, "f": f, "g": g, "fc": fc})
        if n % 50 == 0:
            print(f"  {spec['name']}: features {n}/{len(items)}", flush=True)
    return prepared


def score_structure_methods(prepared: list[dict], models: Models, t: float, methods=STRUCTURE_METHODS) -> dict:
    out = {m: [] for m in methods}
    pairs = []
    for p in prepared:
        it = p["item"]
        idx = [k for k, d in enumerate(p["dets"]) if d["score"] >= t]
        structures = [{"label": p["dets"][k]["label"], "bbox": p["dets"][k]["bbox"]} for k in idx]
        reference = it["structures"]
        pairs.append((structures, reference))
        item = {**it, "structures": structures,
                "proposal_to_reference": match_proposals(structures, reference, MATCH_IOU)}
        sel = torch.tensor(idx, dtype=torch.long)
        f, g, fc = p["f"][sel], p["g"][sel], p["fc"][sel]
        with torch.no_grad():                      # (the alignment's marginals need autograd, so not global)
            lp, lo = s3.ensemble_log_probs([models.slot(f.to(models.device), g.to(models.device))])
        lp, lo = lp.cpu(), lo.cpu()
        log_fdi = models.classifier_log_probs(fc, g)
        row = {"item": item, "log_ptr": lp, "log_occ": lo, "log_fdi": log_fdi}
        for m in methods:
            if m == "geometry_rule_baseline":
                out[m].extend(v2.score_geometry_baseline([item]))
                continue
            if m == "learned_fdi_baseline":
                probs = log_fdi.exp().tolist()
                dets = [{"index": k, "label": s["label"], "centroid": [s["bbox"][0] + s["bbox"][2] / 2,
                                                                      s["bbox"][1] + s["bbox"][3] / 2],
                         "fdi_probabilities": q} for k, (s, q) in enumerate(zip(structures, probs))]
                assignments, _ = decode_learned_fdi(dets, **models.fdi_decoder)
                records = v2._baseline_records(assignments, structures, "fdi_confidence")
            elif m == "slot_chart":
                records = s3.decode_slot_chart_v3(lp, lo)
            elif m == "fused":
                records = fused_records(row)
            elif m == "gap":
                records = ga.decode(row, models.gap_params)
            else:
                raise KeyError(m)
            out[m].append(scored_image(item, records))
    return out, detection_quality(pairs)


def fused_records(row, beta=1.5, penalty=8.0):
    lp = row["log_ptr"].clone().double()
    if beta and row["log_fdi"].shape[0]:
        lp[:, 1:] = lp[:, 1:] + beta * row["log_fdi"].double().T
    return s3.decode_slot_chart_v3(lp, row["log_occ"], s3.assignable_mask(row["item"]["structures"]), penalty)


def score_fdi_detector(items: list[dict], dets: dict[int, list[dict]], t: float, min_score: float):
    scored, pairs = [], []
    for it in items:
        image_id = int(it["image"]["id"])
        if image_id not in dets:
            raise ValueError(f"no FDI-detector output for image {image_id}")
        kept = [d for d in nms([d for d in dets[image_id] if d["score"] >= min_score]) if d["score"] >= t]
        structures, records = fdi_detector_records(kept)
        pairs.append((structures, it["structures"]))
        item = {**it, "structures": structures,
                "proposal_to_reference": match_proposals(structures, it["structures"], MATCH_IOU)}
        scored.append(scored_image(item, records))
    return scored, detection_quality(pairs)


def fdi_detector_files(spec: dict) -> dict[str, Path]:
    files = {}
    for method, key in (("fdi_maskrcnn", "fdi_maskrcnn_detections"), ("fdi_yolo26", "fdi_yolo26_detections")):
        if spec.get(key) and (ROOT / spec[key]).exists():
            files[method] = ROOT / spec[key]
    return files


def choose(rows: dict[float, dict]) -> float:
    """Best all-slots-correct, then slot accuracy, then the higher threshold."""
    return max(rows, key=lambda t: (round(rows[t]["all_slots_correct_image_rate"], 6),
                                    round(rows[t]["slot_accuracy"], 6), t))


# ----------------------------------------------------------------------------------------- stages

def run_select(cfg: dict, models: Models, out_dir: Path):
    spec = cfg["selection_set"]
    min_score = float(cfg.get("min_score", 0.05))
    print(f"selection set {spec['name']}", flush=True)
    prepared = prepare_set(spec, models, min_score)
    grid, quality = {m: {} for m in STRUCTURE_METHODS}, {}
    for t in GRID:
        scored, q = score_structure_methods(prepared, models, t)
        quality[str(t)] = q
        for m, s in scored.items():
            grid[m][t] = point(s)
        print(f"  t={t}: recall={q['recall']:.3f} precision={q['precision']:.3f} "
              + " ".join(f"{m}={grid[m][t]['all_slots_correct_image_rate']:.3f}" for m in STRUCTURE_METHODS), flush=True)
    items = [p["item"] for p in prepared]
    fdi_quality = {}
    for method, path in fdi_detector_files(spec).items():
        dets = load_detections(path)
        grid[method], fdi_quality[method] = {}, {}
        for t in GRID:
            s, q = score_fdi_detector(items, dets, t, min_score)
            grid[method][t] = point(s)
            fdi_quality[method][str(t)] = q
        print(f"  {method}: " + " ".join(f"t={t}:{grid[method][t]['all_slots_correct_image_rate']:.3f}" for t in GRID),
              flush=True)
    chosen = {m: choose(rows) for m, rows in grid.items()}
    result = {"stage": "select", "selection_set": spec["name"], "n_images": len(prepared),
              "rule": "per method: max all-slots-correct, then slot accuracy, then higher threshold",
              "grid": GRID, "nms_iou": NMS_IOU, "match_iou": MATCH_IOU, "min_score": min_score,
              "chosen_threshold": chosen,
              "points": {m: {str(t): v for t, v in rows.items()} for m, rows in grid.items()},
              "structure_detector_quality": quality, "fdi_detector_quality": fdi_quality,
              "detection_files": {"structure": sha256(ROOT / spec["structure_detections"]),
                                  **{m: sha256(p) for m, p in fdi_detector_files(spec).items()}},
              "models": models.provenance}
    (out_dir / "selection.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("chosen thresholds:", chosen, flush=True)


def run_final(cfg: dict, models: Models, out_dir: Path):
    sel = json.loads((out_dir / "selection.json").read_text(encoding="utf-8"))
    chosen = {m: float(t) for m, t in sel["chosen_threshold"].items()}
    min_score = float(sel["min_score"])
    result = {"stage": "final", "chosen_threshold": chosen, "selection_set": sel["selection_set"],
              "models": models.provenance, "sets": {}}
    table = []
    for spec in cfg["test_sets"]:
        name = spec["name"]
        print(f"test set {name}", flush=True)
        prepared = prepare_set(spec, models, min_score)
        items = [p["item"] for p in prepared]
        scored, quality = {}, {}
        for t in sorted({chosen[m] for m in STRUCTURE_METHODS}):
            methods = [m for m in STRUCTURE_METHODS if chosen[m] == t]
            s, q = score_structure_methods(prepared, models, t, methods)
            scored.update(s)
            quality[f"structure_detector@{t}"] = q
        for method, path in fdi_detector_files(spec).items():
            if method not in chosen:
                print(f"  {method}: detections exist but no threshold was selected; skipped", flush=True)
                continue
            scored[method], quality[f"{method}@{chosen[method]}"] = score_fdi_detector(items, load_detections(path),
                                                                                      chosen[method], min_score)
        block = {"n_images": len(prepared), "detector_quality": quality, "methods": {}, "paired_vs_gap": {},
                 "detection_files": {"structure": sha256(ROOT / spec["structure_detections"]),
                                     **{m: sha256(p) for m, p in fdi_detector_files(spec).items()}}}
        for m, s in scored.items():
            block["methods"][m] = {"threshold": chosen[m], **summary(s)}
            est = block["methods"][m]
            table.append([name, m, chosen[m]] + [est[k]["estimate"] if k in est else "" for k in SUMMARY_KEYS])
            print(f"  {m}@{chosen[m]}: slot={est['slot_accuracy']['estimate']:.4f} "
                  f"all={est['all_slots_correct_image_rate']['estimate']:.4f}", flush=True)
        for m in scored:
            if m != PRIMARY:
                block["paired_vs_gap"][m] = paired(scored[PRIMARY], scored[m])
        # Sensitivity only (not used for any choice): point estimates over the whole grid.
        sens = {}
        for t in GRID:
            s, q = score_structure_methods(prepared, models, t)
            sens[str(t)] = {"detector": q, **{m: point(v) for m, v in s.items()}}
        block["sensitivity_grid_point_estimates"] = sens
        result["sets"][name] = block
    (out_dir / "final.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    with (out_dir / "final.csv").open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["set", "method", "threshold", *SUMMARY_KEYS])
        w.writerows(table)
    print(f"wrote {out_dir / 'final.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/anatomy/detector_chart_evaluation.yaml")
    parser.add_argument("--stage", choices=["select", "final"], required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "final" and not (out_dir / "selection.json").exists():
        parser.error("run --stage select first")
    if args.stage == "final" and (out_dir / "final.json").exists():
        parser.error(f"{out_dir / 'final.json'} exists: the test sets are scored once; move it aside to rerun")
    models = Models(cfg, args.device)
    (run_select if args.stage == "select" else run_final)(cfg, models, out_dir)


if __name__ == "__main__":
    main()
