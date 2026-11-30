from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from opg_radchart.data.adapters import (  # noqa: E402
    convert_akudental,
    convert_dentex,
    convert_dual_labeled,
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class PublicAdapterTests(unittest.TestCase):
    def test_dual_converter_uses_only_paired_records(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "a_dual_labels"
            canonical = source / "dataset"
            images = canonical / "images1"
            labels = canonical / "labels"
            output = root / "output"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            (images / "case.png").write_bytes(b"not-a-real-image")
            (labels / "case.json").write_text(
                json.dumps(
                    {
                        "imageWidth": 100,
                        "imageHeight": 50,
                        "shapes": [
                            {
                                "label": "11",
                                "shape_type": "polygon",
                                "points": [[1, 1], [2, 1], [2, 2]],
                            },
                            {
                                "label": "91",
                                "shape_type": "polygon",
                                "points": [[3, 3], [4, 3], [4, 4]],
                            },
                            {
                                "label": "12",
                                "shape_type": "polygon",
                                "points": [[5, 5]],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (labels / "orphan.json").write_text("{}", encoding="utf-8")

            summary = convert_dual_labeled(source, output, version="test")

            instances = read_jsonl(output / "dual_labeled" / "test" / "instances.jsonl")
            self.assertEqual(summary["paired_images"], 1)
            self.assertEqual(summary["orphan_labels"], 1)
            self.assertEqual(summary["invalid_shapes"], 1)
            self.assertEqual(
                summary["invalid_shape_examples"][0]["reason"], "invalid_polygon"
            )
            self.assertEqual(len(instances), 2)
            self.assertEqual(instances[0]["fdi"], 11)
            self.assertEqual(instances[1]["supernumerary_code"], 91)

    def test_akudental_converter_preserves_restorative_parent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "AKUDENTAL-main"
            canonical = source / "AKUDENTAL"
            images = canonical / "images"
            output = root / "output"
            images.mkdir(parents=True)
            (images / "1.jpg").write_bytes(b"not-a-real-image")
            (canonical / "akudental_instances.json").write_text(
                json.dumps(
                    {
                        "categories": [
                            {"id": 1, "name": "11 - Central Incisor"},
                            {"id": 34, "name": "Filling - Crown"},
                        ],
                        "images": [
                            {"id": 1, "file_name": "1.jpg", "width": 20, "height": 10}
                        ],
                        "annotations": [
                            {
                                "id": 1,
                                "image_id": 1,
                                "category_id": 1,
                                "bbox": [1, 1, 5, 5],
                                "segmentation": [],
                            },
                            {
                                "id": 2,
                                "image_id": 1,
                                "category_id": 34,
                                "bbox": [2, 2, 3, 3],
                                "segmentation": [],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            summary = convert_akudental(source, output, version="test")

            instances = read_jsonl(output / "akudental" / "test" / "instances.jsonl")
            restorative = next(
                item for item in instances if item["canonical_label"] == "restorative_treatment"
            )
            self.assertEqual(summary["missing_images"], [])
            self.assertEqual(restorative["mapping_type"], "broader_than_canonical")
            self.assertIsNone(restorative["fdi"])

    def test_dentex_converter_derives_fdi_and_excludes_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "DENTEX"
            output = root / "output"
            source.mkdir()
            training_json = {
                "images": [
                    {"id": 1, "file_name": "train_0.png", "width": 20, "height": 10}
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id_1": 0,
                        "category_id_2": 0,
                        "category_id_3": 2,
                        "bbox": [1, 1, 5, 5],
                        "segmentation": [],
                    }
                ],
                "categories_1": [{"id": 0, "name": "1"}],
                "categories_2": [{"id": 0, "name": "1"}],
                "categories_3": [{"id": 2, "name": "Periapical Lesion"}],
            }
            with zipfile.ZipFile(source / "training_data.zip", "w") as archive:
                archive.writestr(
                    "training_data/quadrant-enumeration-disease/train.json",
                    json.dumps(training_json),
                )
                archive.writestr(
                    "training_data/quadrant-enumeration-disease/xrays/train_0.png",
                    b"image",
                )
            with zipfile.ZipFile(source / "validation_data.zip", "w") as archive:
                archive.writestr(
                    "validation_data/quadrant_enumeration_disease/xrays/val_0.png",
                    b"image",
                )
                archive.writestr(
                    "validation_data/quadrant_enumeration_disease/xrays/.ipynb_checkpoints/val_0-checkpoint.png",
                    b"image",
                )

            summary = convert_dentex(source, output, version="test")

            instances = read_jsonl(output / "dentex" / "test" / "instances.jsonl")
            self.assertEqual(summary["validation_images"], 1)
            self.assertEqual(summary["excluded_validation_checkpoints"], 1)
            self.assertEqual(summary["missing_archive_image_members"], 0)
            self.assertEqual(instances[0]["fdi"], 11)
            images = read_jsonl(output / "dentex" / "test" / "images.jsonl")
            training = [im for im in images if im["source_split"] == "train"]
            self.assertEqual(training[0]["supervision"]["fdi_slot"], "P")
            self.assertEqual(
                instances[0]["finding_label"], "suspected_periapical_lesion"
            )
            self.assertEqual(instances[0]["finding_supervision_state"], "P")


if __name__ == "__main__":
    unittest.main()

