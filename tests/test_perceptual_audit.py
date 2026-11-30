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

from opg_radchart.data.perceptual import audit_perceptual_duplicates  # noqa: E402


class PerceptualAuditTests(unittest.TestCase):
    def test_resized_copy_forms_strong_group(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            canonical = root / "canonical"
            source = root / "source"
            source.mkdir()
            image = Image.new("L", (64, 32))
            image.putdata([(x * 3 + y * 7) % 256 for y in range(32) for x in range(64)])
            image.save(source / "a.png")
            image.resize((128, 64)).save(source / "b.jpg", quality=90)
            for index, name in enumerate(("a.png", "b.jpg"), start=1):
                manifest = canonical / f"dataset{index}" / "v1"
                manifest.mkdir(parents=True)
                record = {
                    "dataset_name": f"dataset{index}",
                    "dataset_version": "v1",
                    "image_id": f"image{index}",
                    "source_image_path": name,
                }
                (manifest / "images.jsonl").write_text(
                    json.dumps(record) + "\n", encoding="utf-8"
                )
                (manifest / "summary.json").write_text(
                    json.dumps({"source_root": str(source)}), encoding="utf-8"
                )

            summary = audit_perceptual_duplicates(canonical, root / "output")
            self.assertEqual(summary["strong_group_count"], 1)
            self.assertEqual(summary["cross_dataset_pair_count"], 1)


if __name__ == "__main__":
    unittest.main()
