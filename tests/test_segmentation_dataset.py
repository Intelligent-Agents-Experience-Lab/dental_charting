import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opg_radchart.datasets import CocoStructureDataset


class CocoStructureDatasetTest(unittest.TestCase):
    def test_category_remapping_masks_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            Image.new("L", (20, 10), 127).save(root / "images" / "case.png")
            payload = {
                "images": [{"id": 7, "file_name": "images/case.png", "width": 20, "height": 10, "dataset_name": "fixture", "leakage_group_id": "group-1"}],
                "categories": [{"id": 10, "name": "tooth_instance"}, {"id": 20, "name": "crown"}],
                "annotations": [
                    {"id": 3, "image_id": 7, "category_id": 10, "bbox": [2, 2, 8, 5], "area": 40, "iscrowd": 0, "segmentation": [[2, 2, 10, 2, 10, 7, 2, 7]]},
                    {"id": 4, "image_id": 7, "category_id": 20, "bbox": [1, 1, 2, 2], "area": 4, "iscrowd": 0, "segmentation": [[1, 1, 3, 1, 3, 3, 1, 3]]},
                ],
            }
            annotation_file = root / "annotations.json"
            annotation_file.write_text(json.dumps(payload), encoding="utf-8")
            dataset = CocoStructureDataset(annotation_file, root, ["tooth_instance"], max_side=10)
            image, target = dataset[0]
            self.assertEqual(dataset.class_names, ["__background__", "tooth_instance"])
            self.assertEqual(tuple(image.shape), (3, 5, 10))
            self.assertEqual(target["labels"].tolist(), [1])
            self.assertEqual(tuple(target["masks"].shape), (1, 5, 10))
            self.assertEqual(target["source_dataset"], "fixture")
            self.assertEqual(target["leakage_group_id"], "group-1")


if __name__ == "__main__":
    unittest.main()
