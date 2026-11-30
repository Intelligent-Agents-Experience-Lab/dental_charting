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

from opg_radchart.data.validation import validate_manifest_directory  # noqa: E402


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


class ManifestValidationTests(unittest.TestCase):
    def test_valid_manifest_passes_with_patient_warning(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            write_jsonl(
                root / "images.jsonl",
                [{"schema_version": "0.1.0", "dataset_name": "fixture", "dataset_version": "test", "image_id": "image:1", "patient_id": None, "source_image_path": "images/1.png"}],
            )
            write_jsonl(
                root / "instances.jsonl",
                [{"schema_version": "0.1.0", "dataset_name": "fixture", "dataset_version": "test", "image_id": "image:1", "instance_id": "instance:1", "canonical_label": "tooth_instance", "fdi": 11}],
            )
            (root / "summary.json").write_text(json.dumps({"images": 1, "instances": 1}), encoding="utf-8")

            report = validate_manifest_directory(root)

            self.assertTrue(report["valid"])
            self.assertEqual(report["errors"], [])
            self.assertEqual(len(report["warnings"]), 1)

    def test_unknown_image_reference_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            write_jsonl(
                root / "images.jsonl",
                [{"schema_version": "0.1.0", "dataset_name": "fixture", "dataset_version": "test", "image_id": "image:1", "source_image_path": "images/1.png"}],
            )
            write_jsonl(
                root / "instances.jsonl",
                [{"schema_version": "0.1.0", "dataset_name": "fixture", "dataset_version": "test", "image_id": "missing", "instance_id": "instance:1", "canonical_label": "tooth_instance"}],
            )
            (root / "summary.json").write_text(json.dumps({"images": 1, "instances": 1}), encoding="utf-8")

            report = validate_manifest_directory(root)

            self.assertFalse(report["valid"])
            self.assertTrue(any("unknown images" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()

