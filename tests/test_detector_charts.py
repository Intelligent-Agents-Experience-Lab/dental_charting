"""CPU tests for the detector-box evaluation helpers (no checkpoints or images needed)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import evaluate_detector_charts as E  # noqa: E402
from opg_radchart.models.anatomy_decoder.rule_based import FDI_SLOTS  # noqa: E402


def det(x, score, label="tooth_instance", w=10.0):
    return {"label": label, "score": score, "bbox": [x, 0.0, w, 20.0]}


def test_nms_then_threshold_equals_threshold_then_nms():
    import random
    rng = random.Random(0)
    dets = [det(rng.uniform(0, 100), rng.random()) for _ in range(60)]
    for t in E.GRID:
        a = [d for d in E.nms(dets) if d["score"] >= t]
        b = E.nms([d for d in dets if d["score"] >= t])
        assert [id(d) for d in a] == [id(d) for d in b]


def test_nms_is_class_agnostic():
    kept = E.nms([det(0, 0.9, "tooth_instance"), det(0.5, 0.8, "residual_root"), det(30, 0.7)])
    assert [d["score"] for d in kept] == [0.9, 0.7]


def test_fdi_detector_records_one_per_slot_and_absent_otherwise():
    dets = [det(0, 0.9, "fdi_11"), det(40, 0.6, "fdi_11"), det(80, 0.8, "fdi_21")]
    structures, records = E.fdi_detector_records(dets)
    assert len(records) == 32 and [r["fdi"] for r in records] == FDI_SLOTS
    by = {r["fdi"]: r for r in records}
    assert structures[by[11]["token"]]["bbox"][0] == 0 and by[11]["occupancy"] == "natural"
    assert by[21]["token"] is not None
    assert sum(r["token"] is not None for r in records) == 2 and len(structures) == 2
    assert all(r["occupancy"] == "absent" for r in records if r["token"] is None)


def test_choose_prefers_all_correct_then_slot_accuracy_then_higher_threshold():
    rows = {0.3: {"all_slots_correct_image_rate": 0.5, "slot_accuracy": 0.9},
            0.5: {"all_slots_correct_image_rate": 0.6, "slot_accuracy": 0.8},
            0.7: {"all_slots_correct_image_rate": 0.6, "slot_accuracy": 0.8}}
    assert E.choose(rows) == 0.7


def test_paired_identical_methods_have_zero_difference():
    img = {"slots": [{"assessable": True, "correct": k % 7 != 0} for k in range(32)]}
    res = E.paired([img] * 10, [img] * 10, resamples=50)
    assert res["diff_slot_accuracy"][0] == 0 and res["mcnemar_a_only_b_only_p"] == [0, 0, 1.0]
