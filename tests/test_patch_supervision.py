import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PatchSupervisionTest(unittest.TestCase):
    def test_only_target_subset_changes_and_source_untouched(self):
        payload = {"images": [
            {"id": 1, "dataset_name": "DENTEX", "source_subset": "quadrant-enumeration-disease", "split": "train",
             "supervision": {"fdi_slot": "E", "quadrant": "E"}},
            {"id": 2, "dataset_name": "DENTEX", "source_subset": "quadrant_enumeration", "split": "train",
             "supervision": {"fdi_slot": "E"}},
            {"id": 3, "dataset_name": "AKUDENTAL", "source_subset": "canonical", "supervision": {"fdi_slot": "E"}}],
            "annotations": [{"id": 9, "image_id": 1}], "categories": []}
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "v0", Path(tmp) / "v1"
            src.mkdir()
            original = json.dumps(payload)
            (src / "instances_train.json").write_text(original)
            (src / "notes.json").write_text("[1, 2]")
            (src / "split_provenance.json").write_text(json.dumps({"images": 3, "seed": 1}))
            subprocess.run([sys.executable, str(ROOT / "scripts/patch_supervision_states.py"),
                            "--source", str(src), "--output", str(out)], check=True, capture_output=True)
            patched = json.loads((out / "instances_train.json").read_text())
            states = {i["id"]: i["supervision"]["fdi_slot"] for i in patched["images"]}
            self.assertEqual(states, {1: "P", 2: "E", 3: "E"})
            self.assertEqual(patched["annotations"], payload["annotations"])
            self.assertEqual((src / "instances_train.json").read_text(), original)
            self.assertEqual((out / "notes.json").read_text(), "[1, 2]")
            provenance = json.loads((out / "PATCH_PROVENANCE.json").read_text())
            self.assertEqual(provenance["files"]["instances_train.json"]["images_changed"],
                             {"quadrant-enumeration-disease": 1})
            with self.assertRaises(subprocess.CalledProcessError):
                subprocess.run([sys.executable, str(ROOT / "scripts/patch_supervision_states.py"),
                                "--source", str(src), "--output", str(out)], check=True, capture_output=True)


if __name__ == "__main__":
    unittest.main()
