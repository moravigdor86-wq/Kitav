from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import lab
from lab import ensure_sample_dataset, join_ordered_line_text, select_line_entries


class TesseractLineSelectionTests(unittest.TestCase):
    def test_sample_registration_preserves_original_bytes_and_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "original.png"
            Image.new("RGB", (64, 48), (20, 30, 40)).save(source)
            original_bytes = source.read_bytes()
            original_hash = lab.sha256(source)

            with patch.object(lab, "WORKSPACE", root / "workspace"):
                sample = ensure_sample_dataset(source)

            copied = Path(sample["image"])
            self.assertTrue(copied.is_file())
            self.assertEqual(copied.read_bytes(), original_bytes)
            self.assertEqual(sample["sha256"], original_hash)
            self.assertEqual(lab.sha256(copied), original_hash)
            self.assertEqual(sample["sample_id"], "page_" + original_hash[:12])

    def test_default_selects_every_detected_line(self):
        entries = [{"id": f"line_{index}"} for index in range(37)]
        selected = select_line_entries(entries)
        self.assertEqual(len(selected), 37)
        self.assertEqual(selected, entries)

    def test_positive_limit_is_an_explicit_quick_run_cap(self):
        entries = [{"id": f"line_{index}"} for index in range(37)]
        selected = select_line_entries(entries, 12)
        self.assertEqual(len(selected), 12)
        self.assertEqual(selected, entries[:12])

    def test_zero_and_negative_limits_mean_no_cap(self):
        entries = [{"id": f"line_{index}"} for index in range(3)]
        self.assertEqual(select_line_entries(entries, 0), entries)
        self.assertEqual(select_line_entries(entries, -1), entries)

    def test_failed_attempts_keep_blank_lines_in_reading_order(self):
        records = [
            {"index": 3, "status": "success", "text": "שלישי"},
            {"index": 1, "status": "error", "text": ""},
            {"index": 2, "status": "success", "text": "שני"},
            {"error": "segmentation failed"},
        ]
        self.assertEqual(join_ordered_line_text(records), "\nשני\nשלישי")

    def test_empty_input_is_safe(self):
        self.assertEqual(select_line_entries([]), [])


if __name__ == "__main__":
    unittest.main()
