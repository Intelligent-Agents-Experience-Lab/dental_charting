from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from audit_datasets import audit_hitl  # noqa: E402


class HitlAuditTests(unittest.TestCase):
    def test_parallel_branch_is_recognized_as_duplicate_representation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "humansintheloop_teeth-segmentation-on-dental-x-ray-images"
            json_branch = dataset / "Teeth Segmentation JSON" / "d2"
            png_branch = dataset / "Teeth Segmentation PNG" / "d2"
            (json_branch / "img").mkdir(parents=True)
            (json_branch / "ann").mkdir()
            (png_branch / "img").mkdir(parents=True)
            for image_dir in (json_branch / "img", png_branch / "img"):
                (image_dir / "1.jpg").write_bytes(b"image")
            (json_branch / "ann" / "1.jpg.json").write_text("{}", encoding="utf-8")

            report = audit_hitl(root)
            self.assertEqual(report["paired_images"], 1)
            self.assertTrue(report["parallel_image_names_identical"])
            self.assertEqual(report["ingestion_policy"], "JSON_branch_only")


if __name__ == "__main__":
    unittest.main()
