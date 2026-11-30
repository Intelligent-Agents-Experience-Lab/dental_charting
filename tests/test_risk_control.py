import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opg_radchart.calibration import (  # noqa: E402
    conformal_risk_control, fit_temperature, hoeffding_bentkus_pvalue, learn_then_test,
    mondrian_calibrate, slot_loss_matrix, fdr_loss_matrix, evaluate_threshold,
)


def synthetic_charts(n, rng):
    scores = rng.uniform(0.3, 1.0, size=(n, 32))
    correct = rng.uniform(size=(n, 32)) < scores          # calibrated scores
    valid = rng.uniform(size=(n, 32)) < 0.9
    return scores, correct, valid


class RiskControlTest(unittest.TestCase):
    def test_slot_loss_is_monotone_and_bounded(self):
        rng = np.random.default_rng(0)
        s, c, v = synthetic_charts(50, rng)
        grid = np.linspace(0, 1, 101)
        loss, cov = slot_loss_matrix(s, c, v, grid)
        self.assertTrue(np.all(np.diff(loss, axis=1) <= 1e-12))
        self.assertTrue(np.all((loss >= 0) & (loss <= 1)))
        self.assertTrue(np.all(np.diff(cov, axis=1) <= 1e-12))

    def test_crc_controls_expected_risk_over_resplits(self):
        rng = np.random.default_rng(1)
        grid = np.linspace(0, 1, 201)
        alpha, risks = 0.05, []
        for _ in range(200):
            s, c, v = synthetic_charts(400, rng)
            loss, _ = slot_loss_matrix(s, c, v, grid)
            fit = conformal_risk_control(loss[:200], grid, alpha)
            k = fit["index"]
            risks.append(loss[200:, k].mean() if k is not None else 0.0)
        self.assertLessEqual(np.mean(risks), alpha + 0.005)

    def test_crc_rejects_non_monotone_loss(self):
        with self.assertRaises(ValueError):
            conformal_risk_control(np.array([[0.1, 0.2, 0.0]]), [0.1, 0.2, 0.3], 0.1)

    def test_ltt_holds_with_high_probability(self):
        rng = np.random.default_rng(2)
        grid = np.linspace(0, 1, 101)
        alpha, delta, failures = 0.1, 0.1, 0
        for _ in range(100):
            s, c, v = synthetic_charts(600, rng)
            loss, _ = fdr_loss_matrix(s, c, v, grid)
            fit = learn_then_test(loss[:300], grid, alpha, delta)
            if fit["index"] is not None and loss[300:, fit["index"]].mean() > alpha:
                failures += 1
        self.assertLessEqual(failures / 100, delta + 0.05)

    def test_hb_pvalue_edges(self):
        self.assertEqual(hoeffding_bentkus_pvalue(0.2, 100, 0.1), 1.0)
        self.assertLess(hoeffding_bentkus_pvalue(0.0, 1000, 0.1), 1e-6)

    def test_mondrian_small_group_abstains(self):
        loss = np.zeros((40, 3))
        groups = ["A"] * 35 + ["B"] * 5
        out = mondrian_calibrate(loss, groups, [0.1, 0.5, 0.9], 0.1, min_group_size=30)
        self.assertTrue(math.isinf(out["B"]["threshold"]))
        self.assertEqual(out["A"]["threshold"], 0.1)

    def test_evaluate_threshold_infinite_means_no_autofill(self):
        rng = np.random.default_rng(3)
        s, c, v = synthetic_charts(10, rng)
        r = evaluate_threshold(s, c, v, math.inf)
        self.assertEqual(r["coverage"], 0.0)
        self.assertEqual(r["slot_error_rate"], 0.0)

    def test_temperature_recovers_scaling(self):
        torch.manual_seed(0)
        logits = torch.randn(4000, 5) * 3
        labels = torch.distributions.Categorical(logits=logits).sample()
        t = fit_temperature(logits * 2.0, labels)        # overconfident by x2
        self.assertAlmostEqual(float(t), 2.0, delta=0.25)

    def test_cli_end_to_end(self):
        rng = np.random.default_rng(4)
        from opg_radchart.models.anatomy_decoder.rule_based import FDI_SLOTS
        images = []
        for i in range(120):
            s, c, v = synthetic_charts(1, rng)
            images.append({"image_id": i, "group": "A" if i % 2 else "B",
                           "partition": "calibration" if i < 80 else "test",
                           "slots": [{"fdi": f, "score": float(s[0, j]), "correct": bool(c[0, j]),
                                      "assessable": bool(v[0, j])} for j, f in enumerate(FDI_SLOTS)]})
        with tempfile.TemporaryDirectory() as tmp:
            pred, out = Path(tmp) / "p.json", Path(tmp) / "r.json"
            pred.write_text(json.dumps({"images": images}))
            for extra in ([], ["--mondrian", "--min-group-size", "10"],
                          ["--risk", "any_chart_error"], ["--method", "ltt", "--mondrian"]):
                subprocess.run([sys.executable, str(ROOT / "scripts/calibrate_chart_risk.py"), "--predictions", str(pred),
                                "--alpha", "0.1", "--output", str(out), *extra], check=True, capture_output=True)
                report = json.loads(out.read_text())
                self.assertIn("test", report)
                self.assertIn("auto_fill_fdp", report["test"])
                self.assertNotIn("Infinity", out.read_text())
                self.assertTrue(out.with_suffix(".risk_coverage.csv").exists())


if __name__ == "__main__":
    unittest.main()
