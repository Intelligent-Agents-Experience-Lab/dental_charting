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

from opg_radchart.data.coco_finalize import finalize_unified_coco  # noqa: E402


class CocoFinalizeTests(unittest.TestCase):
    def test_candidate_pair_is_kept_in_validation_split(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images_dir = root / "images"
            images_dir.mkdir()
            image = Image.new("L", (64, 32))
            image.putdata([(x * 3 + y * 7) % 256 for y in range(32) for x in range(64)])
            image.save(images_dir / "one.png")
            image.resize((128, 64)).save(images_dir / "two.jpg", quality=90)
            payload = {
                "info": {},
                "categories": [{"id": 1, "name": "tooth_instance"}],
                "images": [
                    {
                        "id": 1, "file_name": "images/one.png", "canonical_image_id": "one",
                        "dataset_name": "a", "source_split": "train",
                    },
                    {
                        "id": 2, "file_name": "images/two.jpg", "canonical_image_id": "two",
                        "dataset_name": "b", "source_split": "validation",
                    },
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1},
                    {"id": 2, "image_id": 2, "category_id": 1},
                ],
            }
            (root / "annotations.json").write_text(json.dumps(payload), encoding="utf-8")

            summary = finalize_unified_coco(root, root / "audit")
            validation = json.loads(
                (root / "instances_validation.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["cross_dataset_candidate_pair_count"], 1)
            self.assertEqual(len(validation["images"]), 2)


if __name__ == "__main__":
    unittest.main()
