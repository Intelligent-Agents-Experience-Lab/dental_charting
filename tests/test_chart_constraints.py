import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opg_radchart.models.anatomy_decoder import FDI_SLOTS, decode_fdi_slots


class ChartConstraintTests(unittest.TestCase):
    def test_assignments_are_unique_and_monotonic(self):
        detections = [
            {"label": "tooth_instance", "confidence": 0.9, "centroid": [x, 200], "bbox_xyxy": [x - 5, 180, x + 5, 220]}
            for x in (100, 300, 500, 700)
        ]
        assignments, unmatched = decode_fdi_slots(detections, 800, 600)
        self.assertFalse(unmatched)
        self.assertEqual(len(assignments), len(set(assignments)))
        self.assertTrue(set(assignments).issubset(set(FDI_SLOTS)))
        matched_x = [assignments[fdi]["centroid"][0] for fdi in FDI_SLOTS if fdi in assignments]
        self.assertEqual(matched_x, sorted(matched_x))

    def test_supernumerary_is_never_forced_into_normal_slot(self):
        detection = {"label": "supernumerary_tooth", "confidence": 0.9, "centroid": [400, 200], "bbox_xyxy": [390, 180, 410, 220]}
        assignments, unmatched = decode_fdi_slots([detection], 800, 600)
        self.assertEqual(assignments, {})
        self.assertEqual(unmatched, [detection])

    def test_tightly_cropped_arch_keeps_edge_teeth(self):
        detections = []
        for y in (600, 950):
            for x in (760, 855, 950, 1045, 1140, 1235, 1330, 1425, 1520, 1615, 1710, 1805, 1900, 1995, 2090, 2185):
                detections.append({"label": "tooth_instance", "confidence": 0.99, "centroid": [x, y], "bbox_xyxy": [x - 20, y - 40, x + 20, y + 40]})
        assignments, unmatched = decode_fdi_slots(detections, 2943, 1435)
        self.assertEqual(len(assignments), 32)
        self.assertFalse(unmatched)


if __name__ == "__main__":
    unittest.main()
