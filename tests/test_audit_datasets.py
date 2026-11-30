from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.audit_datasets import (
    audit_dual_labeled,
    audit_partial_downloads,
    audit_zip,
    matching_stems,
)


class AuditDatasetsTests(unittest.TestCase):
    def test_partial_download_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            partial = root / "sample.crdownload"
            partial.write_bytes(b"partial")

            results = audit_partial_downloads(root)

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].path, "sample.crdownload")
            self.assertEqual(results[0].size_bytes, 7)
            self.assertEqual(results[0].state, "active_or_recent")

    def test_zip_central_directory_is_audited(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_path = root / "data.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("labels/example.json", json.dumps({"ok": True}))

            result = audit_zip(archive_path, root)

            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["entries"], 1)
            self.assertEqual(result["suffix_counts"][".json"], 1)

    def test_matching_stems_quarantines_orphan_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images1"
            labels = root / "labels"
            images.mkdir()
            labels.mkdir()
            (images / "one.png").write_bytes(b"image")
            (images / "two.png").write_bytes(b"image")
            (labels / "one.json").write_text("{}", encoding="utf-8")
            (labels / "orphan.json").write_text("{}", encoding="utf-8")

            result = matching_stems(images, labels)

            self.assertEqual(result["images"], 2)
            self.assertEqual(result["json_labels"], 2)
            self.assertEqual(result["matched_stems"], 1)
            self.assertEqual(result["images_without_json"], 1)
            self.assertEqual(result["json_without_image"], 1)

    def test_dual_labeled_nested_extraction_is_discovered(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            canonical = root / "a_dual_labels" / "dataset"
            images = canonical / "images1"
            labels = canonical / "labels"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            (images / "case.png").write_bytes(b"image")
            (labels / "case.json").write_text("{}", encoding="utf-8")

            result = audit_dual_labeled(root)

            self.assertEqual(result["path"], "a_dual_labels/dataset")
            self.assertEqual(result["pairing"]["matched_stems"], 1)


if __name__ == "__main__":
    unittest.main()

