"""Deterministic monotonic FDI assignment baseline (B4)."""

from __future__ import annotations

from functools import lru_cache


UPPER_SLOTS = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER_SLOTS = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]
FDI_SLOTS = UPPER_SLOTS + LOWER_SLOTS


def _monotonic_assign(detections: list[dict], slots: list[int], image_width: int) -> tuple[dict[int, dict], list[dict]]:
    ordered = sorted(detections, key=lambda item: item["centroid"][0])
    if not ordered:
        return {}, []
    # Legacy central-half heuristic retained for ablation. This span was
    # adjusted on one example; it is not a validated population arch prior.
    slot_x = [(0.25 + 0.50 * index / 15) * image_width for index in range(16)]
    missing_penalty = 0.18
    unmatched_penalty = 0.18

    @lru_cache(maxsize=None)
    def solve(i: int, j: int):
        if i == len(ordered) and j == len(slots):
            return 0.0, ()
        choices = []
        if j < len(slots):
            cost, path = solve(i, j + 1)
            choices.append((cost + missing_penalty, (("missing", i, j),) + path))
        if i < len(ordered):
            cost, path = solve(i + 1, j)
            choices.append((cost + unmatched_penalty, (("unmatched", i, j),) + path))
        if i < len(ordered) and j < len(slots):
            distance = abs(ordered[i]["centroid"][0] - slot_x[j]) / image_width
            cost, path = solve(i + 1, j + 1)
            choices.append((cost + distance, (("match", i, j),) + path))
        return min(choices, key=lambda item: item[0])

    _, path = solve(0, 0)
    assignments: dict[int, dict] = {}
    unmatched: list[dict] = []
    for action, i, j in path:
        if action == "match":
            assignments[slots[j]] = ordered[i]
        elif action == "unmatched":
            unmatched.append(ordered[i])
    return assignments, unmatched


def decode_fdi_slots(detections: list[dict], image_width: int, image_height: int) -> tuple[dict[int, dict], list[dict]]:
    assignable = [item for item in detections if item["label"] != "supernumerary_tooth"]
    explicit_unmatched = [item for item in detections if item["label"] == "supernumerary_tooth"]
    # The horizontal midline is a deterministic baseline; a learned jaw head is
    # planned and will replace this without changing the output contract.
    upper = [item for item in assignable if item["centroid"][1] < image_height * 0.52]
    lower = [item for item in assignable if item["centroid"][1] >= image_height * 0.52]
    upper_assignments, upper_unmatched = _monotonic_assign(upper, UPPER_SLOTS, image_width)
    lower_assignments, lower_unmatched = _monotonic_assign(lower, LOWER_SLOTS, image_width)
    assignments = {**upper_assignments, **lower_assignments}
    return assignments, explicit_unmatched + upper_unmatched + lower_unmatched
