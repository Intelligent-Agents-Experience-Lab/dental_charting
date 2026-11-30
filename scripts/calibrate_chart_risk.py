"""Fit and audit a risk-controlled auto-fill threshold for chart slots.

Input: a slot-prediction JSON produced by ``scripts/train_slot_chart.py --export``
(or any adapter emitting the same schema)::

    {"images": [{"image_id": 1, "group": "AKUDENTAL", "partition": "calibration",
                 "slots": [{"fdi": 11, "score": 0.97, "correct": true, "assessable": true}, ...]},
                ...]}

``partition`` must be ``calibration`` or ``test``. Thresholds are fitted on the
calibration images only and then frozen; the test images are scored once.

    python scripts/calibrate_chart_risk.py --predictions outputs/slot_chart/predictions.json \
        --alpha 0.02 --method crc --mondrian --output outputs/metrics/chart_risk_control.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opg_radchart.calibration.risk_control import (  # noqa: E402
    conformal_risk_control, evaluate_threshold, fdr_loss_matrix, learn_then_test,
    mondrian_calibrate, slot_loss_matrix,
    chart_event_loss_matrix,
)
from opg_radchart.models.anatomy_decoder.rule_based import FDI_SLOTS  # noqa: E402
from opg_radchart.evaluation.integrity import assert_disjoint, identity_keys  # noqa: E402


def load(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = {"calibration": [], "test": []}
    identities = {"calibration": [], "test": []}
    for image in payload["images"]:
        part = image.get("partition")
        if part not in rows:
            raise ValueError(f"image {image.get('image_id')}: partition must be calibration|test")
        identities[part].append(image)
        seen = set()
        scores = np.zeros(32)
        correct = np.zeros(32, bool)
        valid = np.zeros(32, bool)
        for slot in image["slots"]:
            fdi = slot["fdi"]
            if type(fdi) is not int or fdi not in FDI_SLOTS or fdi in seen:
                raise ValueError("Each slot must have a unique permanent integer FDI number")
            seen.add(fdi)
            if type(slot["correct"]) is not bool or type(slot.get("assessable", True)) is not bool:
                raise ValueError("correct and assessable must be JSON booleans")
            j = FDI_SLOTS.index(int(slot["fdi"]))
            scores[j] = float(slot["score"])
            correct[j] = bool(slot["correct"])
            valid[j] = bool(slot.get("assessable", True))
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError("Scores must be finite and in [0,1]")
        if not valid.any():
            raise ValueError("Every included image needs at least one assessable reference slot")
        rows[part].append((image["image_id"], str(image.get("group", "all")), scores, correct, valid))
    assert_disjoint(identities)
    for part, images in identities.items():
        seen = set()
        for image in images:
            keys = set(identity_keys(image))
            if seen & keys:
                raise ValueError(f"Repeated patient/duplicate group in {part}; use one prespecified image per independent unit")
            seen.update(keys)
    return rows


def stack(rows):
    ids, groups, s, c, v = zip(*rows)
    return list(ids), np.array(groups), np.stack(s), np.stack(c), np.stack(v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.02, help="target slot-error rate (crc) or FDP (ltt)")
    parser.add_argument("--delta", type=float, default=0.1, help="LTT failure probability")
    parser.add_argument("--method", choices=["crc", "ltt"], default="crc")
    parser.add_argument("--risk", choices=["slot_error", "any_chart_error"], default="slot_error",
                        help="CRC endpoint: wrong slots / assessable slots, or any accepted error per chart")
    parser.add_argument("--mondrian", action="store_true", help="calibrate within each group")
    parser.add_argument("--min-group-size", type=int, default=30)
    parser.add_argument("--grid", type=int, default=501)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.grid < 2:
        parser.error("--grid must be at least 2")
    if args.method == "ltt" and args.risk != "slot_error":
        parser.error("--risk applies to CRC; LTT controls mean within-chart FDP")

    rows = load(args.predictions)
    if not rows["calibration"] or not rows["test"]:
        raise ValueError("Both calibration and test partitions are required")
    _, g_cal, s_cal, c_cal, v_cal = stack(rows["calibration"])
    _, g_test, s_test, c_test, v_test = stack(rows["test"])
    thresholds = np.linspace(0.0, 1.0, args.grid)
    loss_fn = (chart_event_loss_matrix if args.risk == "any_chart_error" else slot_loss_matrix) if args.method == "crc" else fdr_loss_matrix
    loss_cal, cov_cal = loss_fn(s_cal, c_cal, v_cal, thresholds)

    report = {"alpha": args.alpha, "method": args.method, "mondrian": args.mondrian,
              "endpoint_scope": "Correctness defined by supplied slot records; no implied finding-level or clinical guarantee",
              "reference_scope": "assessable slots only; unlabelled entries are not evaluated",
              "independence_scope": "Available identities checked; training independence and exchangeability require provenance audit",
              "guarantee_scope": "CRC expected marginal loss; LTT population mean risk with calibration confidence, not individual-patient bounds",
              "mondrian_scope": "Within-group assumptions; LTT delta applies per group, not simultaneously across all groups",
              "risk": ("any_auto_fill_error_rate" if args.risk == "any_chart_error" else "slot_error_rate") if args.method == "crc" else "auto_fill_fdp",
              "n_calibration": int(len(g_cal)), "n_test": int(len(g_test)),
              "calibration_groups": {str(k): int((g_cal == k).sum()) for k in sorted(set(g_cal))},
              "test_groups": {str(k): int((g_test == k).sum()) for k in sorted(set(g_test))}}
    source = json.loads(args.predictions.read_text(encoding="utf-8"))
    report["prediction_provenance"] = {k: source[k] for k in
        ("checkpoint", "evaluation_boxes", "endpoint_scope", "identity_audit", "provenance_note") if k in source}
    if args.mondrian:
        fitted = mondrian_calibrate(loss_cal, g_cal, thresholds, args.alpha, args.method, args.delta, args.min_group_size)
        report["fitted"] = fitted
        per_group = {}
        for group in sorted(set(g_test)):
            m = g_test == group
            threshold = fitted.get(str(group), {}).get("threshold", math.inf)  # unseen group -> abstain
            per_group[str(group)] = evaluate_threshold(s_test[m], c_test[m], v_test[m], threshold)
        n = sum(r["n_images"] for r in per_group.values())
        report["test"] = {"by_group": per_group,
                          "slot_error_rate": sum(r["slot_error_rate"] * r["n_images"] for r in per_group.values()) / n,
                          "auto_fill_fdp": sum(r["auto_fill_fdp"] * r["n_images"] for r in per_group.values()) / n,
                          "any_auto_fill_error_rate": sum(r["any_auto_fill_error_rate"] * r["n_images"] for r in per_group.values()) / n,
                          "coverage": sum(r["coverage"] * r["n_images"] for r in per_group.values()) / n}
    else:
        fitted = conformal_risk_control(loss_cal, thresholds, args.alpha) if args.method == "crc" \
            else learn_then_test(loss_cal, thresholds, args.alpha, args.delta)
        fitted.pop("tested", None)
        report["fitted"] = fitted
        report["test"] = evaluate_threshold(s_test, c_test, v_test, fitted["threshold"], g_test)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # A threshold above the maximum possible score expresses abstention in
    # portable JSON; JSON Infinity is non-standard and breaks strict readers.
    def portable(value):
        if isinstance(value, dict):
            return {k: portable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [portable(v) for v in value]
        if isinstance(value, float) and math.isinf(value):
            return 1.0000000000000002
        return value
    report = portable(report)
    args.output.write_text(json.dumps(report, indent=2, default=float, allow_nan=False), encoding="utf-8")
    # Risk-coverage curve on the TEST partition (descriptive; thresholds already frozen).
    loss_test, cov_test = slot_loss_matrix(s_test, c_test, v_test, thresholds)
    with args.output.with_suffix(".risk_coverage.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["threshold", "calibration_risk", "calibration_coverage", "test_slot_error_rate", "test_coverage"])
        for k, t in enumerate(thresholds):
            writer.writerow([f"{t:.4f}", f"{loss_cal[:, k].mean():.6f}", f"{cov_cal[:, k].mean():.6f}",
                             f"{loss_test[:, k].mean():.6f}", f"{cov_test[:, k].mean():.6f}"])
    print(json.dumps({k: v for k, v in report.items() if k != "fitted"}, indent=2, default=float))


if __name__ == "__main__":
    main()
