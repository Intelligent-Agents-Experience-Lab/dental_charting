from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from opg_radchart.data.adapters import convert_oralxrays9  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class OralXraysAdapterTests(unittest.TestCase):
    def test_positive_only_semantics_and_wisdom_tooth_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "OralXrays-9"
            output = root / "output"
            (source / "annotations").mkdir(parents=True)
            names = [
                "Apical Periodontitis",
                "Decay",
                "Wisdom Tooth",
                "Missing Tooth",
                "Dental Filling",
                "Root Canal Filling",
                "Implant",
                "Porcelain Crown",
                "Ceramic Bridge",
            ]
            categories = [
                {"id": index, "name": name}
                for index, name in enumerate(names, start=1)
            ]
            for split in ("train2017", "val2017"):
                (source / split).mkdir()
                (source / split / f"{split}.jpg").write_bytes(b"image")
                payload = {
                    "categories": categories,
                    "images": [
                        {
                            "id": 1,
                            "file_name": f"{split}.jpg",
                            "width": 20,
                            "height": 10,
                        }
                    ],
                    "annotations": [
                        {"id": 1, "image_id": 1, "category_id": 4, "bbox": [1, 2, 3, 4]},
                        {"id": 2, "image_id": 1, "category_id": 3, "bbox": [2, 3, 4, 5]},
                        {"id": 3, "image_id": 1, "category_id": 0, "bbox": [3, 4, 5, 6]},
                    ],
                }
                annotation_path = (
                    source / "annotations" / f"instances_{split}.json"
                )
                annotation_path.write_text(json.dumps(payload), encoding="utf-8")

            summary = convert_oralxrays9(source, output, version="test")
            instances = read_jsonl(
                output / "oralxrays9" / "test" / "instances.jsonl"
            )
            missing = next(
                item for item in instances if item["source_label"] == "Missing Tooth"
            )
            wisdom = next(
                item for item in instances if item["source_label"] == "Wisdom Tooth"
            )
            self.assertEqual(summary["images"], 2)
            self.assertEqual(summary["undefined_category_annotations"], 2)
            self.assertEqual(missing["canonical_label"], "missing")
            self.assertEqual(missing["supervision_state"], "P")
            self.assertEqual(wisdom["mapping_type"], "excluded")
            self.assertEqual(wisdom["supervision_state"], "N")


if __name__ == "__main__":
    unittest.main()
