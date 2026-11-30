"""Reference matching for detector-input slot evaluation (COCO xywh boxes).

Matching is used only for scoring, never to choose the model's inputs. A missed
reference structure remains an incorrect present slot, not an absence target.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_proposals(proposals, references, iou_threshold=0.5):
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0,1]")
    def boxes(items):
        x = np.asarray([s["bbox"] for s in items], dtype=float).reshape(-1, 4)
        if not np.isfinite(x).all() or (x[:, 2:] <= 0).any():
            raise ValueError("Expected finite xywh boxes with positive width and height")
        return x
    p, r = boxes(proposals), boxes(references)
    if not len(p) or not len(r):
        return {}
    low = np.maximum(p[:, None, :2], r[None, :, :2])
    high = np.minimum(p[:, None, :2] + p[:, None, 2:], r[None, :, :2] + r[None, :, 2:])
    intersection = np.maximum(high - low, 0).prod(-1)
    union = p[:, 2:].prod(-1)[:, None] + r[:, 2:].prod(-1)[None, :] - intersection
    iou = intersection / union
    # Maximise valid match count first and IoU second; invalid matches must not
    # consume a reference that could have matched another proposal.
    eligible = iou >= iou_threshold
    reward = eligible * (min(len(p), len(r)) + 1 + iou)
    rows, cols = linear_sum_assignment(-reward)
    return {int(i): int(j) for i, j in zip(rows, cols) if eligible[i, j]}
