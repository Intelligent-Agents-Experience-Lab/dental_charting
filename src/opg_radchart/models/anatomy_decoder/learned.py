"""Experimental contextual FDI classification and selective ordered decoding.

Probabilities are uncalibrated. Skipping a slot is NOT evidence of absence.
The geometry baseline remains in rule_based.py for controlled comparisons.
"""
from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import nn

from .rule_based import FDI_SLOTS, UPPER_SLOTS, LOWER_SLOTS


class ContextualFDINet(nn.Module):
    """Frozen vision features + box geometry + within-image set attention.

    One image per forward; no sequence positional embeddings. The set head is
    permutation equivariant. Geometry is normalized to the image dimensions.
    """
    def __init__(self, backbone="vit_small_patch14_dinov2.lvd142m", pretrained=True,
                 image_size=224, dimension=192, layers=2, heads=4, dropout=0.1,
                 use_geometry=True, encoder=None):
        super().__init__()
        if encoder is None:
            import timm
            encoder = timm.create_model(backbone, pretrained=pretrained,
                                        num_classes=0, global_pool="token", img_size=image_size)
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        cfg = getattr(encoder, "pretrained_cfg", {})
        self.register_buffer("mean", torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1))
        self.visual = nn.Linear(encoder.num_features, dimension)
        self.geometry = nn.Sequential(nn.Linear(4, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.use_geometry = use_geometry
        self.context = (nn.TransformerEncoder(nn.TransformerEncoderLayer(
            dimension, heads, dimension * 4, dropout, activation="gelu",
            batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
            if layers else nn.Identity())
        self.classifier = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, 32))

    def forward(self, crops, geometry):
        if crops.ndim != 4 or geometry.shape != (len(crops), 4) or not len(crops):
            raise ValueError("Expected nonempty crops [N,3,H,W] and geometry [N,4]")
        # Keep frozen backbone deterministic even while the set head trains.
        self.encoder.eval()
        with torch.no_grad():
            features = torch.cat([self.encoder((chunk - self.mean) / self.std)
                                  for chunk in crops.split(8)], dim=0)
        tokens = self.visual(features)
        if self.use_geometry:
            tokens = tokens + self.geometry(geometry)
        return self.classifier(self.context(tokens.unsqueeze(0)).squeeze(0))


def decode_learned_fdi(detections, min_probability=0.35, min_margin=0.05):
    """Unique, monotonic partial assignment from 32-way learned probabilities.

    No fixed jaw height or arch span. Jaw derives from posterior mass. Low
    evidence is rejected; DP resolves competing detections without renumbering
    the remaining teeth consecutively. Thresholds are development settings,
    not calibrated operating points. Supernumeraries remain outside the chart.
    """
    if not 0 < min_probability < 1 or not 0 <= min_margin < 1:
        raise ValueError("Invalid selective decoding thresholds")
    jaws = [[], []]
    unmatched = []
    for detection in detections:
        item = dict(detection)
        if item["label"] == "supernumerary_tooth":
            item["fdi_review_reason"] = "supernumerary"
            unmatched.append(item)
            continue
        probabilities = item.get("fdi_probabilities")
        if probabilities is None:
            item["fdi_review_reason"] = "no_learned_evidence"
            unmatched.append(item)
            continue
        if (len(probabilities) != 32 or any(not math.isfinite(p) or p < 0 or p > 1 for p in probabilities)
                or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-4)):
            raise ValueError("FDI probabilities must be a finite normalized 32-vector")
        best, second = sorted(probabilities, reverse=True)[:2]
        if best < min_probability or best - second < min_margin:
            item["fdi_review_reason"] = "ambiguous_numbering"
            unmatched.append(item)
            continue
        jaw = int(sum(probabilities[16:]) > sum(probabilities[:16]))
        jaws[jaw].append(item)
    assignments = {}
    for jaw, slots in enumerate((UPPER_SLOTS, LOWER_SLOTS)):
        ordered = sorted(jaws[jaw], key=lambda item: item["centroid"][0])

        @lru_cache(None)
        def solve(i, j):
            if i == len(ordered):
                return 0.0, ()
            if j == 16:
                return 0.0, tuple(("reject", k, 0) for k in range(i, len(ordered)))
            value, path = solve(i + 1, j)
            choices = [(value, (("reject", i, j),) + path), solve(i, j + 1)]
            p = ordered[i]["fdi_probabilities"][jaw * 16 + j]
            if p > min_probability:
                value, path = solve(i + 1, j + 1)
                choices.append((value + math.log(p / min_probability), (("match", i, j),) + path))
            return max(choices, key=lambda choice: choice[0])

        for action, i, j in solve(0, 0)[1]:
            item = dict(ordered[i])
            if action == "match":
                item["fdi_confidence"] = item["fdi_probabilities"][jaw * 16 + j]
                item["fdi_review_reason"] = "uncalibrated_learned_assignment"
                assignments[slots[j]] = item
            else:
                item["fdi_review_reason"] = "anatomical_assignment_conflict"
                unmatched.append(item)
    return assignments, unmatched
