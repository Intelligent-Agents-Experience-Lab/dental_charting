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

from opg_radchart.data.hitl_adapter import (  # noqa: E402
    convert_hitl_teeth_segmentation,
)


class HitlAdapterTests(unittest.TestCase):
    def test_universal_numbers_are_converted_to_fdi(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "hitl"
            branch = source / "Teeth Segmentation JSON" / "d2"
            (branch / "img").mkdir(parents=True)
            (branch / "ann").mkdir()
            (branch / "img" / "1.jpg").write_bytes(b"image")
            payload = {
                "size": {"width": 100, "height": 50},
                "objects": [
                    {
                        "id": 1,
                        "classTitle": "1",
                        "geometryType": "polygon",
                        "points": {"exterior": [[1, 1], [5, 1], [5, 5]], "interior": []},
                    },
                    {
                        "id": 2,
                        "classTitle": "32",
                        "geometryType": "polygon",
                        "points": {"exterior": [[6, 1], [9, 1], [9, 5]], "interior": []},
                    },
                ],
            }
            (branch / "ann" / "1.jpg.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            output = root / "canonical"
            summary = convert_hitl_teeth_segmentation(source, output, version="test")
            instances = [
                json.loads(line)
                for line in (output / "hitl_teeth_segmentation" / "test" / "instances.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(summary["images"], 1)
            self.assertEqual([item["fdi"] for item in instances], [18, 48])


if __name__ == "__main__":
    unittest.main()
