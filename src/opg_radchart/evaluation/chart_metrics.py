"""Chart-level metrics: the unit of clinical use is the whole 32-slot chart."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from opg_radchart.models.anatomy_decoder.rule_based import FDI_SLOTS, LOWER_SLOTS, UPPER_SLOTS

from .bootstrap import bootstrap_ci


def ordering_violations(assignments: dict[int, float]) -> dict:
    """Count left-right order inversions among assigned slots.

    Args:
        assignments: FDI number -> horizontal centroid (pixels or normalised) of the
            structure assigned to that slot. Image left = patient right, matching
            the slot order used by ``rule_based.UPPER_SLOTS/LOWER_SLOTS``.
    """
    inversions, pairs = 0, 0
    for jaw in (UPPER_SLOTS, LOWER_SLOTS):
        xs = [assignments[f] for f in jaw if f in assignments]
        for i in range(len(xs)):
            for j in range(i + 1, len(xs)):
                pairs += 1
                inversions += int(xs[i] > xs[j])
    return {"inversions": inversions, "pairs": pairs, "violated": inversions > 0}


def chart_summary(images: Sequence[dict], resamples: int = 2000) -> dict:
    """Summarise per-image slot records.

    Each image is ``{"image_id", "group"?, "slots": [32 records with
    assessable/correct/reference_absent/occupancy], "ordering"?: ordering_violations}``.
    Reported per image so the bootstrap resamples images.
    """
    rows = []
    for image in images:
        fdis = [s["fdi"] for s in image["slots"] if "fdi" in s]
        if fdis and (len(fdis) != len(image["slots"]) or len(fdis) != len(set(fdis)) or not set(fdis) <= set(FDI_SLOTS)):
            raise ValueError("Slots must have unique valid FDI identifiers")
        slots = [s for s in image["slots"] if s["assessable"]]
        n = len(slots)
        if n > 32:
            raise ValueError("A permanent chart cannot contain more than 32 slots")
        wrong = [s for s in slots if not s["correct"]]
        rows.append({
            "assessable": n,
            "correct": n - len(wrong),
            "all_correct": n > 0 and not wrong,
            "complete": n == 32,
            "unknown": sum(s["occupancy"] == "unknown" for s in slots),
            "false_absent": sum(s["occupancy"] == "absent" and not s["reference_absent"] for s in slots),
            "false_present": sum(s["occupancy"] not in {"absent", "unknown"} and s["reference_absent"] for s in slots),
            "wrong_present": sum(s["occupancy"] not in {"absent", "unknown"} and not s["reference_absent"] and not s["correct"] for s in slots),
            "order_violated": bool(image.get("ordering", {}).get("violated", False)),
        })
    if not rows:
        raise ValueError("No images to summarise")
    a = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}
    patient_ids = [im.get("patient_id") for im in images]
    has_patient = [p is not None and str(p).strip() != "" for p in patient_ids]
    if any(has_patient) and not all(has_patient):
        raise ValueError("Patient clustering requires patient_id for every image")
    clusters = patient_ids if all(has_patient) else None
    def ci(stat):
        return bootstrap_ci(stat, len(rows), clusters=clusters, resamples=resamples)
    def complete_rate(idx):
        selected = idx[a["complete"][idx] > 0]
        return float(a["all_correct"][selected].mean()) if len(selected) else None
    def assessable_rate(idx):
        selected = idx[a["assessable"][idx] > 0]
        return float(a["all_correct"][selected].mean()) if len(selected) else None
    slot_acc = lambda idx: float(a["correct"][idx].sum() / a["assessable"][idx].sum()) if a["assessable"][idx].sum() else None
    mean_of = lambda key: (lambda idx: float(a[key][idx].mean()))
    return {
        "n_images": len(rows),
        "n_assessable_slots": int(a["assessable"].sum()),
        "n_complete_reference_images": int(a["complete"].sum()),
        "n_images_without_assessable_reference": int((a["assessable"] == 0).sum()),
        "slot_accuracy": ci(slot_acc),
        "all_slots_correct_image_rate": ci(complete_rate),
        "all_assessable_slots_correct_image_rate": ci(assessable_rate),
        "false_absent_per_image": ci(mean_of("false_absent")),
        "false_present_per_image": ci(mean_of("false_present")),
        "unknown_slots_per_image": ci(mean_of("unknown")),
        "wrong_number_or_state_per_image": ci(mean_of("wrong_present")),
        "ordering_violation_image_rate": ci(mean_of("order_violated")),
        "unit_of_resampling": "patient" if clusters is not None else "image",
        "endpoint_scope": "structure_assignment_and_occupancy; excludes condition correctness",
        "reference_note": "Complete means 32 assessable reference slots; inferred absence is not independent clinical annotation.",
    }
