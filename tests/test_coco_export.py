from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from opg_radchart.data.coco_export import export_unified_coco  # noqa: E402


class CocoExportTests(unittest.TestCase):
    def test_polygon_and_finding_are_exported(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            manifest = root / "canonical" / "fixture" / "v1"
            output = root / "coco"
            source.mkdir()
            manifest.mkdir(parents=True)
            Image.new("L", (20, 10)).save(source / "image.png")
            image = {
                "dataset_name": "fixture",
                "dataset_version": "v1",
                "image_id": "fixture:1",
                "source_image_path": "image.png",
                "patient_id": None,
                "supervision": {},
            }
            instance = {
                "image_id": "fixture:1",
                "instance_id": "fixture:1:ann:1",
                "canonical_label": "tooth_instance",
                "supervision_state": "E",
                "finding_label": "suspected_caries",
                "finding_supervision_state": "P",
                "geometry": {
                    "type": "polygon",
                    "points": [[1, 1], [5, 1], [5, 5], [1, 5]],
                },
                "fdi": 11,
            }
            (manifest / "images.jsonl").write_text(json.dumps(image) + "\n", encoding="utf-8")
            (manifest / "instances.jsonl").write_text(json.dumps(instance) + "\n", encoding="utf-8")
            (manifest / "summary.json").write_text(
                json.dumps(
                    {
                        "source_root": str(source),
                        "dataset_name": "fixture",
                        "dataset_version": "v1",
                    }
                ),
                encoding="utf-8",
            )

            summary = export_unified_coco(root / "canonical", output)
            payload = json.loads((output / "annotations.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["images"], 1)
            self.assertEqual(summary["annotations"], 2)
            self.assertEqual(len(payload["annotations"][0]["segmentation"][0]), 8)
            self.assertTrue((output / payload["images"][0]["file_name"]).is_file())


if __name__ == "__main__":
    unittest.main()
