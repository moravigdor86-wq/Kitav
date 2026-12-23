from __future__ import annotations

import unittest

from lab import join_ordered_line_text, select_line_entries


class TesseractLineSelectionTests(unittest.TestCase):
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
