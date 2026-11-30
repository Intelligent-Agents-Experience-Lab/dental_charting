from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from opg_radchart.data.dedup import audit_exact_duplicates  # noqa: E402


class DuplicateAuditTests(unittest.TestCase):
    def test_identical_files_share_recommended_group(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            canonical = root / "canonical" / "fixture" / "v1"
            output = root / "audit"
            source.mkdir()
            canonical.mkdir(parents=True)
            (source / "a.jpg").write_bytes(b"same")
            (source / "b.jpg").write_bytes(b"same")
            records = [
                {
                    "dataset_name": name,
                    "dataset_version": "v1",
                    "image_id": name,
                    "source_image_path": path,
                }
                for name, path in (("one", "a.jpg"), ("two", "b.jpg"))
            ]
            (canonical / "images.jsonl").write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            (canonical / "summary.json").write_text(
                json.dumps({"source_root": str(source)}), encoding="utf-8"
            )

            summary = audit_exact_duplicates(canonical.parent.parent, output)
            with (output / "exact_hash_registry.csv").open(
                encoding="utf-8", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(summary["duplicate_group_count"], 1)
            self.assertEqual(summary["cross_dataset_duplicate_group_count"], 1)
            self.assertEqual(rows[0]["recommended_group_id"], rows[1]["recommended_group_id"])


if __name__ == "__main__":
    unittest.main()
