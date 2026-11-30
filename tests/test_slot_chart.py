import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from opg_radchart.models.anatomy_decoder.rule_based import FDI_SLOTS, UPPER_SLOTS  # noqa: E402
from opg_radchart.models.anatomy_decoder.slot_chart import (  # noqa: E402
    ABSENT, OCCUPANCY, SlotChartNet, build_slot_targets, decode_slot_chart, slot_chart_loss, slot_correctness,
)
from opg_radchart.evaluation.chart_metrics import chart_summary, ordering_violations  # noqa: E402


def tooth(fdi, label="tooth_instance"):
    return {"label": label, "fdi": fdi, "bbox": [0, 0, 1, 1]}


class TargetTest(unittest.TestCase):
    def test_exhaustive_image_marks_unclaimed_slots_absent(self):
        t = build_slot_targets([tooth(11), tooth(21), tooth(36, "implant")], "E", absent_weight=0.5)
        j11, j36 = FDI_SLOTS.index(11), FDI_SLOTS.index(36)
        self.assertEqual(int(t["pointer"][j11]), 1)
        self.assertEqual(int(t["occupancy"][j36]), OCCUPANCY.index("implant"))
        j48 = FDI_SLOTS.index(48)
        self.assertEqual(int(t["pointer"][j48]), 0)
        self.assertEqual(int(t["occupancy"][j48]), ABSENT)
        self.assertAlmostEqual(float(t["weight"][j48]), 0.5)

    def test_positive_only_image_never_infers_absence(self):
        t = build_slot_targets([tooth(11)], "P")
        self.assertEqual(int((t["pointer"] == 0).sum()), 0)
        self.assertEqual(int((t["pointer"] >= 0).sum()), 1)

    def test_unnumbered_assignable_structure_blocks_absence(self):
        t = build_slot_targets([tooth(11), tooth(None, "implant")], "E")
        self.assertEqual(int((t["pointer"] == 0).sum()), 0)

    def test_duplicate_fdi_left_unsupervised(self):
        t = build_slot_targets([tooth(11), tooth(11)], "E")
        self.assertEqual(int(t["pointer"][FDI_SLOTS.index(11)]), -100)

    def test_supernumerary_is_never_a_slot(self):
        t = build_slot_targets([tooth(11), tooth(None, "supernumerary_tooth")], "E")
        self.assertEqual(int((t["pointer"] == 0).sum()), 31)


class ModelTest(unittest.TestCase):
    def test_forward_handles_empty_image(self):
        model = SlotChartNet(16, dimension=32, heads=4)
        out = model(torch.zeros(0, 16), torch.zeros(0, 4))
        self.assertEqual(tuple(out["pointer_logits"].shape), (32, 1))
        records = decode_slot_chart(out)
        self.assertTrue(all(r["occupancy"] == "absent" for r in records))

    def test_decoding_is_one_to_one(self):
        torch.manual_seed(0)
        model = SlotChartNet(16, dimension=32, heads=4)
        records = decode_slot_chart(model(torch.randn(10, 16), torch.rand(10, 4)))
        tokens = [r["token"] for r in records if r["token"] is not None]
        self.assertEqual(len(tokens), len(set(tokens)))
        self.assertEqual(len(records), 32)

    def test_overfits_one_chart_including_absence(self):
        torch.manual_seed(0)
        present = [18, 17, 16, 14, 13, 12, 11, 21, 22, 23, 24, 26, 27, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36]
        structures = [tooth(f) for f in present]
        targets = build_slot_targets(structures, "E", absent_weight=1.0)
        feats = torch.randn(len(present), 16)
        geom = torch.tensor([[(UPPER_SLOTS.index(f) if f in UPPER_SLOTS else [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38].index(f)) / 16,
                              0.3 if f in UPPER_SLOTS else 0.7, 0.05, 0.2] for f in present])
        model = SlotChartNet(16, dimension=64, heads=4, dropout=0.0)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for _ in range(300):
            opt.zero_grad()
            loss = slot_chart_loss(model(feats, geom), targets)
            loss.backward()
            opt.step()
        model.eval()
        slots = slot_correctness(decode_slot_chart(model(feats, geom)), targets)
        self.assertTrue(all(s["correct"] for s in slots if s["assessable"]))
        self.assertTrue(any(s["occupancy"] == "absent" and s["correct"] for s in slots))


class MetricsTest(unittest.TestCase):
    def test_ordering_violations(self):
        self.assertFalse(ordering_violations({18: 0.1, 17: 0.2, 11: 0.4, 21: 0.5})["violated"])
        self.assertEqual(ordering_violations({18: 0.3, 17: 0.2})["inversions"], 1)

    def test_chart_summary_counts(self):
        slot = lambda occ, correct, ref_absent: {"assessable": True, "correct": correct, "occupancy": occ, "reference_absent": ref_absent}
        images = [{"slots": [slot("natural", True, False)] * 31 + [slot("absent", False, False)]},
                  {"slots": [slot("natural", True, False)] * 32}]
        summary = chart_summary(images, resamples=50)
        self.assertAlmostEqual(summary["all_slots_correct_image_rate"]["estimate"], 0.5)
        self.assertAlmostEqual(summary["false_absent_per_image"]["estimate"], 0.5)


class ScriptTest(unittest.TestCase):
    def test_load_cache_score_and_baseline(self):
        import train_slot_chart as script
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.new("RGB", (200, 100), (90, 90, 90)).save(tmp / "a.png")
            anns = [{"id": k + 1, "image_id": 1, "category_id": 1, "bbox": [10 + 10 * k, 20, 8, 25], "fdi": f}
                    for k, f in enumerate([18, 17, 16, 15, 14, 13, 12, 11])]
            payload = {"images": [{"id": 1, "file_name": "a.png", "width": 200, "height": 100, "dataset_name": "AKUDENTAL",
                                   "supervision": {"fdi_slot": "E"}}],
                       "categories": [{"id": 1, "name": "tooth_instance"}], "annotations": anns}
            (tmp / "ann.json").write_text(json.dumps(payload))
            images = script.load_images(tmp / "ann.json")
            self.assertEqual(len(images), 1)
            overridden = script.load_images(tmp / "ann.json", fdi_state_overrides={"AKUDENTAL": "P"})
            self.assertEqual(overridden[0]["fdi_state"], "P")
            self.assertEqual(int((overridden[0]["targets"]["pointer"] == 0).sum()), 0)
            encoder = nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(12, 8))
            cache = script.FrozenFeatureCache("dummy", tmp, tmp / "cache", 32, "cpu", encoder=encoder)
            f1, _ = cache(images[0]["image"], [s["bbox"] for s in images[0]["structures"]])
            f2, _ = cache(images[0]["image"], [s["bbox"] for s in images[0]["structures"]])
            self.assertTrue(torch.equal(f1, f2))
            model = SlotChartNet(8, dimension=32, heads=4)
            scored = script.score_slot_model(model, images, cache, "cpu")
            baseline = script.score_geometry_baseline(images)
            for result in (scored, baseline):
                summary = script.summarise(result, 50)
                self.assertIn("AKUDENTAL", summary["by_source"])


if __name__ == "__main__":
    unittest.main()
