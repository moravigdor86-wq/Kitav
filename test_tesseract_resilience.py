from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("kitav_lab_resilience", ROOT / "lab.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class FakeOutput:
    DICT = object()


class TextOnlyTesseract:
    @staticmethod
    def image_to_string(image, **kwargs):
        return "טקסט שנקרא בהצלחה"

    @staticmethod
    def image_to_data(image, **kwargs):
        raise RuntimeError("Tesseract installation has no configs/tsv")


class TesseractResilienceTests(unittest.TestCase):
    def test_page_text_survives_when_tsv_metadata_is_unavailable(self):
        image = Image.new("RGB", (80, 40), "white")
        result = MODULE.read_tesseract_page(
            TextOnlyTesseract, FakeOutput.DICT, image, psm=6
        )

        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["text"], "טקסט שנקרא בהצלחה")
        self.assertGreater(result["char_count"], 0)
        self.assertFalse(result["tsv_supported"])
        self.assertIn("configs/tsv", result["tsv_error"])
        self.assertIsNone(result["mean_confidence"])

    def test_full_read_reports_word_metadata(self):
        class CompleteTesseract:
            @staticmethod
            def image_to_string(image, **kwargs):
                return "טקסט מלא"

            @staticmethod
            def image_to_data(image, **kwargs):
                return {"conf": ["70", "85", "-1"]}

        image = Image.new("RGB", (80, 40), "white")
        result = MODULE.read_tesseract_page(
            CompleteTesseract, FakeOutput.DICT, image, psm=4
        )

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["tsv_supported"])
        self.assertEqual(result["mean_confidence"], 77.5)


if __name__ == "__main__":
    unittest.main()
