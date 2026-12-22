from __future__ import annotations

import unittest

from kitav_engine.evaluation.compare import _adapt_prediction
from kitav_engine.evaluation.metrics import (
    bbox_iou,
    character_error_rate,
    edit_distance,
    evaluate_document_payloads,
    line_detection_metrics,
    word_error_rate,
)


class EvaluationMetricsTests(unittest.TestCase):
    def test_lab_results_json_is_used_without_manual_text_copying(self):
        report = {
            "engines": {
                "heocr": {"text_from_line_crops": "טקסט מתוך HeOCR", "line_reads": []},
                "tesseract": {
                    "page_results": {"page_psm_6": {"text": "טקסט חלופי"}},
                },
                "kitav_hybrid_segmentation": {
                    "predictions": [{"bbox": [1, 2, 100, 20], "center_y": 11}],
                },
            },
        }
        adapted, sources = _adapt_prediction(report)

        self.assertEqual(adapted["text"], "טקסט מתוך HeOCR")
        self.assertEqual(adapted["lines"], [{"bbox": [1, 2, 100, 20], "center_y": 11}])
        self.assertEqual(sources["format"], "kitav_lab_results_json")
        self.assertEqual(sources["text_source"], "heocr.text_from_line_crops")
        self.assertEqual(sources["line_source"], "kitav_hybrid_segmentation.predictions")

    def test_lab_results_uses_the_segmentation_engine_selected_by_auto_router(self):
        report = {
            "engines": {
                "automatic_selection": {"selected_engine": "legacy_local_fallback"},
                "kitav_hybrid_segmentation": {
                    "predictions": [{"bbox": [20, 20, 120, 40]}],
                },
                "kitav_local_segmentation": {
                    "predictions": [{"bbox": [10, 10, 110, 30]}],
                },
            },
        }
        adapted, sources = _adapt_prediction(report)

        self.assertEqual(adapted["lines"], [{"bbox": [10, 10, 110, 30]}])
        self.assertEqual(sources["line_source"], "kitav_local_segmentation.predictions")

    def test_lab_results_falls_back_to_tesseract_when_heocr_has_no_text(self):
        report = {
            "engines": {
                "heocr": {"text_from_line_crops": ""},
                "tesseract": {"page_results": {"page_psm_6": {"text": "תוצאת Tesseract"}}},
                "kitav_local_segmentation": {"predictions": []},
            },
        }
        adapted, sources = _adapt_prediction(report)

        self.assertEqual(adapted["text"], "תוצאת Tesseract")
        self.assertEqual(sources["text_source"], "tesseract.page_results.page_psm_6.text")
        self.assertEqual(adapted["lines"], [])

    def test_levenshtein_distance(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance([], []), 0)

    def test_cer_and_wer_are_normalized_and_explicit(self):
        cer = character_error_rate("אבג", "אבגי")
        self.assertEqual(cer["edits"], 1)
        self.assertAlmostEqual(cer["rate"], 1 / 3)

        wer = word_error_rate("שלום עולם", "שלום עולם!")
        self.assertEqual(wer["edits"], 1)
        self.assertAlmostEqual(wer["rate"], 0.5)

    def test_optional_whitespace_ignoring_for_cer(self):
        with_spaces = character_error_rate("אב ג", "אבג")
        without_spaces = character_error_rate("אב ג", "אבג", ignore_whitespace=True)
        self.assertEqual(with_spaces["edits"], 1)
        self.assertEqual(without_spaces["edits"], 0)

    def test_empty_reference_is_reported_as_undefined(self):
        result = character_error_rate("", "טקסט")
        self.assertFalse(result["defined"])
        self.assertIsNone(result["rate"])
        self.assertEqual(result["reason"], "empty_reference")

    def test_bbox_iou_and_polygon_bbox(self):
        self.assertAlmostEqual(bbox_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)
        polygon = [[0, 0], [10, 0], [10, 10], [0, 10]]
        self.assertEqual(bbox_iou({"polygon": polygon}, [0, 0, 10, 10]), 1.0)

    def test_line_detection_f1_counts_missed_and_extra_lines(self):
        reference = [
            {"bbox": [0, 0, 100, 20]},
            {"bbox": [0, 30, 100, 50]},
        ]
        prediction = [
            {"bbox": [2, 0, 98, 20]},
            {"bbox": [0, 70, 100, 90]},
        ]
        result = line_detection_metrics(reference, prediction, iou_threshold=0.5)
        self.assertEqual(result["true_positive"], 1)
        self.assertEqual(result["false_positive"], 1)
        self.assertEqual(result["false_negative"], 1)
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["f1"], 0.5)

    def test_matching_maximizes_number_of_valid_pairs(self):
        reference = [
            [0, 0, 100, 20],
            [0, 0, 60, 20],
        ]
        prediction = [
            [0, 0, 60, 20],
            [30, 0, 100, 20],
        ]
        result = line_detection_metrics(reference, prediction, iou_threshold=0.5)
        self.assertEqual(result["true_positive"], 2)

    def test_document_evaluation_omits_private_text_from_result(self):
        reference = {"text": "תמלול אמת", "lines": [[0, 0, 100, 20]]}
        prediction = {"text": "תמלול שגוי", "lines": [[0, 0, 90, 20]]}
        result = evaluate_document_payloads(reference, prediction)
        encoded = str(result)
        self.assertNotIn("תמלול אמת", encoded)
        self.assertNotIn("תמלול שגוי", encoded)
        self.assertIn("cer", result["text"])
        self.assertIn("f1", result["line_detection"])


if __name__ == "__main__":
    unittest.main()
