from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from kitav_engine.evaluation.compare import (
    _adapt_prediction, _benchmark_all_engines, _check_source_identity, _render_html_report,
    main as evaluation_main,
)
from kitav_engine.evaluation.metrics import (
    bbox_iou,
    character_error_rate,
    edit_distance,
    evaluate_document_payloads,
    line_detection_metrics,
    reading_order_metrics,
    word_error_rate,
)


class EvaluationMetricsTests(unittest.TestCase):
    def test_benchmark_compares_every_ocr_and_segmentation_engine(self):
        reference = {
            "human_verified": True,
            "text": "ברוך הבא",
            "lines": [
                {"bbox": [0, 0, 100, 20]},
                {"bbox": [0, 30, 100, 50]},
            ],
        }
        engines = {
            "automatic_selection": {"selected_engine": "hybrid_multiview"},
            "heocr": {
                "text_from_line_crops": "ברוך הבא",
                "whole_page": {"text": "ברוך"},
                "line_count_detected": 2,
                "line_count_supplied": 2,
                "line_evaluation_complete": True,
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 100, 20], "text": "ברוך"},
                    {"status": "success", "bbox": [0, 30, 100, 50], "text": "הבא"},
                ],
                "r4d_line_reads": [
                    {"status": "success", "text": "ברוך הבא"},
                ],
            },
            "tesseract": {
                "page_results": {
                    "page_psm_6": {"text": "ברוך הבא"},
                    "page_psm_4": {"text": "ברוך"},
                },
                "line_text_preview": "ברוך",
            },
            "kitav_local_segmentation": {
                "status": "success",
                "predictions": [
                    {"bbox": [0, 0, 100, 20]},
                    {"bbox": [0, 30, 100, 50]},
                ],
            },
            "kitav_hybrid_segmentation": {
                "status": "success",
                "predictions": [
                    {"bbox": [1, 0, 99, 20]},
                    {"bbox": [0, 31, 100, 49]},
                ],
            },
            "r4d": {
                "status": "success",
                "geometry": {
                    "lines": [
                        {"polygon": [[0, 0], [100, 0], [100, 20], [0, 20]]},
                        {"polygon": [[0, 30], [100, 30], [100, 50], [0, 50]]},
                    ],
                },
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )

        self.assertIn("heocr_line_crops", result["ocr_engines"])
        self.assertIn("heocr_whole_page", result["ocr_engines"])
        self.assertIn("tesseract_page_psm_6", result["ocr_engines"])
        self.assertIn("tesseract_page_psm_4", result["ocr_engines"])
        self.assertIn("tesseract_line_crops", result["ocr_engines"])
        self.assertEqual(result["ocr_engines"]["heocr_line_crops"]["cer"]["rate"], 0.0)
        self.assertEqual(result["rankings"]["ocr_by_lowest_cer_then_wer"][0], "heocr_line_crops")

        self.assertAlmostEqual(result["line_detection_engines"]["kitav_local"]["f1"], 1.0)
        self.assertAlmostEqual(result["line_detection_engines"]["kitav_hybrid"]["f1"], 1.0)
        self.assertAlmostEqual(result["line_detection_engines"]["r4d_geometry"]["f1"], 1.0)
        self.assertEqual(result["automatic_selection"]["selected_line_detection_result"], "kitav_hybrid")
        self.assertTrue(result["reference"]["human_verified"])

    def test_benchmark_reports_reading_order_separately_from_geometry(self):
        reference = {
            "human_verified": True,
            "text": "ראשון\nשני",
            "lines": [
                {"bbox": [0, 0, 100, 20], "reading_order": 0},
                {"bbox": [0, 30, 100, 50], "reading_order": 1},
            ],
        }
        engines = {
            "kitav_hybrid_segmentation": {
                "status": "success",
                "predictions": [
                    {"bbox": [0, 0, 100, 20], "reading_order": 1},
                    {"bbox": [0, 30, 100, 50], "reading_order": 0},
                ],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        item = result["line_detection_engines"]["kitav_hybrid"]

        self.assertEqual(item["f1"], 1.0)
        self.assertEqual(item["reading_order"]["accuracy"], 0.0)
        self.assertEqual(
            result["rankings"]["reading_order_by_highest_accuracy"],
            ["kitav_hybrid"],
        )
        page = _render_html_report({"multi_engine_benchmark": result})
        self.assertIn("סדר קריאה", page)
        self.assertIn("0.00%", page)

    def test_reading_order_ranking_excludes_page_with_missed_truth_lines(self):
        reference = {
            "text": "ראשון שני שלישי",
            "lines": [
                {"bbox": [0, 0, 100, 20], "reading_order": 0},
                {"bbox": [0, 30, 100, 50], "reading_order": 1},
                {"bbox": [0, 60, 100, 80], "reading_order": 2},
            ],
        }
        engines = {
            "kitav_hybrid_segmentation": {
                "status": "success",
                "predictions": [
                    {"bbox": [0, 0, 100, 20], "reading_order": 0},
                    {"bbox": [0, 30, 100, 50], "reading_order": 1},
                ],
            },
        }
        benchmark = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        item = benchmark["line_detection_engines"]["kitav_hybrid"]

        self.assertEqual(item["reading_order"]["accuracy"], 1.0)
        self.assertEqual(item["reading_order"]["matched_lines"], 2)
        self.assertNotIn("kitav_hybrid", benchmark["rankings"]["reading_order_by_highest_accuracy"])

    def test_partial_segmentation_is_visible_but_excluded_from_ranking(self):
        reference = {
            "human_verified": True,
            "text": "ראשון\nשני",
            "lines": [
                {"bbox": [0, 0, 100, 20]},
                {"bbox": [0, 30, 100, 50]},
            ],
        }
        engines = {
            "kitav_hybrid_segmentation": {
                "status": "error",
                "predictions": [
                    {"bbox": [0, 0, 100, 20]},
                ],
            },
            "kitav_local_segmentation": {
                "status": "success",
                "predictions": [
                    {"bbox": [0, 0, 100, 20]},
                    {"bbox": [0, 30, 100, 50]},
                ],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )

        self.assertFalse(result["line_detection_engines"]["kitav_hybrid"]["coverage_complete"])
        self.assertEqual(result["line_detection_engines"]["kitav_hybrid"]["f1"], 2 / 3)
        self.assertTrue(result["line_detection_engines"]["kitav_local"]["coverage_complete"])
        self.assertEqual(result["rankings"]["line_detection_by_highest_f1"], ["kitav_local"])
        page = _render_html_report({"multi_engine_benchmark": result})
        self.assertIn("חלקי", page)
        self.assertIn("מלא", page)

    def test_benchmark_records_engine_versions_and_model_fingerprints(self):
        reference = {"text": "ברוך", "lines": [{"bbox": [0, 0, 100, 20]}]}
        engines = {
            "heocr": {
                "version": "0.4.22",
                "model_inventory": {
                    "handwriting_line_reader": {
                        "status": "verified", "sha256": "a" * 64,
                        "expected_sha256": "a" * 64, "path": "C:/private/cache/model",
                    },
                },
                "line_evaluation_complete": True,
                "line_count_supplied": 1,
                "line_reads": [{"status": "success", "bbox": [0, 0, 100, 20], "text": "ברוך"}],
                "text_from_line_crops": "ברוך",
            },
            "tesseract": {
                "version": "5.3.0",
                "hebrew_model_sha256": "b" * 64,
                "line_evaluation_complete": True,
                "line_reads": [{"status": "success", "bbox": [0, 0, 100, 20], "text": "ברוך"}],
                "page_results": {"page_psm_6": {"text": "ברוך"}},
            },
            "kitav_hybrid_segmentation": {
                "predictions": [{"bbox": [0, 0, 100, 20]}],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5,
            ignore_whitespace=False, project_version="0.4.6",
        )

        self.assertEqual(
            result["ocr_engines"]["heocr_line_crops"]["engine_metadata"]["reader"]["package_version"],
            "0.4.22",
        )
        self.assertEqual(
            result["ocr_engines"]["heocr_line_crops"]["engine_metadata"]["segmentation_engine"],
            "kitav_hybrid_multiview_curved_v2",
        )
        self.assertEqual(
            result["ocr_engines"]["tesseract_page_psm_6"]["engine_metadata"]["version"],
            "5.3.0",
        )
        self.assertEqual(
            result["ocr_engines"]["tesseract_page_psm_6"]["engine_metadata"]["hebrew_model_sha256"],
            "b" * 64,
        )
        self.assertEqual(
            result["line_detection_engines"]["kitav_hybrid"]["engine_metadata"]["lab_version"],
            "0.4.6",
        )
        metadata = str(result["engine_configurations"])
        self.assertNotIn("C:/private/cache", metadata)
        self.assertNotIn("model path", metadata)

    def test_reference_image_hash_must_match_lab_source(self):
        reference = {"image": {"sha256": "a" * 64, "width": 100, "height": 50}}
        matching = {"sample": {"sha256": "A" * 64, "width": 100, "height": 50}}
        result = _check_source_identity(reference, matching)
        self.assertEqual(result["status"], "verified_match")
        self.assertTrue(result["same_source_verified"])
        self.assertEqual(result["dimensions"]["status"], "verified_match")

        dimension_mismatch = {"sample": {"sha256": "a" * 64, "width": 101, "height": 50}}
        with self.assertRaisesRegex(ValueError, "dimensions do not match"):
            _check_source_identity(reference, dimension_mismatch)

        mismatching = {"sample": {"sha256": "b" * 64, "width": 100, "height": 50}}
        with self.assertRaisesRegex(ValueError, "does not match"):
            _check_source_identity(reference, mismatching)

        malformed = {"sample": {"sha256": "not-a-sha256"}}
        with self.assertRaisesRegex(ValueError, "64-character hexadecimal"):
            _check_source_identity(reference, malformed)

        partial = _check_source_identity(reference, {"sample": {}})
        self.assertEqual(partial["status"], "partial_identity")
        self.assertFalse(partial["same_source_verified"])

    def test_computed_reference_hash_must_match_pasted_expected_run_hash(self):
        reference = {
            "image": {
                "sha256": "a" * 64,
                "expected_sha256_from_lab": "b" * 64,
            },
        }
        prediction = {"sample": {"sha256": "a" * 64}}
        with self.assertRaisesRegex(ValueError, "does not match the expected hash copied"):
            _check_source_identity(reference, prediction)

    def test_reference_dimensions_must_match_oriented_run_dimensions(self):
        reference = {
            "image": {"sha256": "e" * 64, "width": 1200, "height": 1600},
        }
        matching_run = {
            "sample": {"sha256": "e" * 64, "width": 1200, "height": 1600},
        }
        result = _check_source_identity(reference, matching_run)
        self.assertEqual(result["dimensions"]["status"], "verified_match")
        self.assertEqual(
            result["dimensions"]["coordinate_space"],
            "exif_transposed_image_pixels",
        )

        rotated_dimensions = {
            "sample": {"sha256": "e" * 64, "width": 1600, "height": 1200},
        }
        with self.assertRaisesRegex(ValueError, "dimensions do not match"):
            _check_source_identity(reference, rotated_dimensions)

    def test_reference_dimensions_must_match_dimensions_loaded_from_run_json(self):
        reference = {
            "image": {
                "sha256": "f" * 64,
                "width": 1000,
                "height": 1400,
                "expected_dimensions_from_lab": {"width": 1000, "height": 1400},
            },
        }
        prediction = {
            "sample": {"sha256": "f" * 64, "width": 1000, "height": 1400},
        }
        result = _check_source_identity(reference, prediction)
        self.assertEqual(result["dimensions"]["status"], "verified_match")
        self.assertEqual(
            result["dimensions"]["expected_from_lab"],
            {"width": 1000, "height": 1400},
        )

        altered_reference = {
            "image": {
                "sha256": "f" * 64,
                "width": 1000,
                "height": 1400,
                "expected_dimensions_from_lab": {"width": 1400, "height": 1000},
            },
        }
        with self.assertRaisesRegex(ValueError, "reference annotation and expected KITAV image dimensions"):
            _check_source_identity(altered_reference, prediction)

    def test_invalid_reference_dimensions_are_rejected(self):
        reference = {"image": {"sha256": "e" * 64, "width": True, "height": 1600}}
        matching_run = {"sample": {"sha256": "e" * 64, "width": 1200, "height": 1600}}
        with self.assertRaisesRegex(ValueError, "positive integer"):
            _check_source_identity(reference, matching_run)

    def test_pasted_expected_hash_is_not_misreported_as_computed_identity(self):
        expected = "c" * 64
        matching_run = {"sample": {"sha256": expected, "width": 100, "height": 50}}
        reference = {
            "image": {
                "sha256": None,
                "expected_sha256_from_lab": expected,
                "width": 100,
                "height": 50,
            },
        }
        result = _check_source_identity(reference, matching_run)
        self.assertEqual(result["status"], "expected_hash_matches_run")
        self.assertFalse(result["same_source_verified"])
        self.assertEqual(
            result["hash_evidence"],
            "pasted_hash_matches_run_but_local_image_digest_was_not_computed",
        )

        wrong_expected = {
            "image": {
                "expected_sha256_from_lab": "d" * 64,
                "width": 100,
                "height": 50,
            },
        }
        with self.assertRaisesRegex(ValueError, "pasted expected SHA-256 does not match"):
            _check_source_identity(wrong_expected, matching_run)

    def test_r4d_ocr_document_text_keeps_blank_failed_line_positions(self):
        reference = {
            "text": "ברוך\nהבא",
            "lines": [
                {"bbox": [0, 0, 100, 20], "text": "ברוך"},
                {"bbox": [0, 30, 100, 50], "text": "הבא"},
            ],
        }
        engines = {
            "heocr": {
                "r4d_line_count_supplied": 2,
                "r4d_line_reads": [
                    {"status": "error", "bbox": [0, 0, 100, 20], "text": ""},
                    {"status": "success", "bbox": [0, 30, 100, 50], "text": "הבא"},
                ],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )

        reading = result["ocr_engines"]["heocr_on_r4d_crops"]
        self.assertTrue(reading["coverage_complete"])
        self.assertAlmostEqual(reading["cer"]["rate"], 5 / 8)
        self.assertAlmostEqual(reading["wer"]["rate"], 0.5)
        per_line = result["ocr_line_engines"]["heocr_on_r4d_crops"]["text"]["per_line"]
        self.assertEqual(per_line[0]["cer"]["edits"], 4)
        self.assertEqual(per_line[1]["cer"]["edits"], 0)

    def test_completed_zero_line_runs_are_scored_as_missed_text_lines(self):
        reference = {
            "human_verified": True,
            "text": "שורה שלא זוהתה",
            "lines": [{"bbox": [0, 0, 100, 20], "text": "שורה שלא זוהתה"}],
        }
        engines = {
            "automatic_selection": {"selected_engine": "legacy_local_fallback"},
            "kitav_local_segmentation": {"status": "success", "predictions": []},
            "heocr": {
                "text_from_line_crops": "",
                "line_evaluation_complete": True,
                "line_count_detected": 0,
                "line_count_supplied": 0,
                "line_reads": [],
            },
            "tesseract": {
                "line_evaluation_complete": True,
                "line_count_detected": 0,
                "line_reads": [],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )

        self.assertIn("heocr_line_crops", result["ocr_engines"])
        self.assertIn("tesseract_line_crops", result["ocr_engines"])
        self.assertTrue(result["ocr_engines"]["heocr_line_crops"]["coverage_complete"])
        self.assertTrue(result["ocr_engines"]["tesseract_line_crops"]["coverage_complete"])
        self.assertEqual(result["ocr_line_engines"]["heocr_line_crops"]["line_detection"]["false_negative"], 1)
        self.assertEqual(result["ocr_line_engines"]["heocr_line_crops"]["text"]["cer"]["rate"], 1.0)
        self.assertEqual(result["ocr_line_engines"]["tesseract_line_crops"]["text"]["cer"]["rate"], 1.0)

    def test_completed_but_empty_ocr_outputs_are_scored_as_errors(self):
        reference = {
            "human_verified": True,
            "text": "שלום עולם",
            "lines": [{"bbox": [0, 0, 100, 20], "text": "שלום עולם"}],
        }
        engines = {
            "heocr": {
                "whole_page": {"text": ""},
                "text_from_line_crops": "",
                "line_evaluation_complete": True,
                "line_count_supplied": 1,
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 100, 20], "text": ""},
                ],
            },
            "tesseract": {
                "page_results": {
                    "page_psm_6": {"status": "success", "text": ""},
                },
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )

        self.assertIn("heocr_whole_page", result["ocr_engines"])
        self.assertIn("heocr_line_crops", result["ocr_engines"])
        self.assertIn("tesseract_page_psm_6", result["ocr_engines"])
        self.assertEqual(result["ocr_engines"]["heocr_whole_page"]["cer"]["rate"], 1.0)
        self.assertTrue(result["ocr_engines"]["heocr_line_crops"]["coverage_complete"])
        line_text = result["ocr_line_engines"]["heocr_line_crops"]["text"]
        self.assertEqual(line_text["cer"]["rate"], 1.0)
        self.assertEqual(line_text["per_line"][0]["status"], "evaluated")

    def test_tesseract_line_coverage_rejects_extra_geometry_free_records(self):
        reference = {
            "human_verified": True,
            "text": "שלום",
            "lines": [{"bbox": [0, 0, 100, 20], "text": "שלום"}],
        }
        engines = {
            "tesseract": {
                "line_evaluation_complete": True,
                "line_count_detected": 1,
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 100, 20], "text": "שלום"},
                    {"status": "error", "text": ""},
                ],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        page = result["ocr_engines"]["tesseract_line_crops"]
        line = result["ocr_line_engines"]["tesseract_line_crops"]

        self.assertFalse(page["coverage_complete"])
        self.assertFalse(line["coverage_complete"])
        self.assertNotIn("tesseract_line_crops", result["rankings"]["line_ocr_by_lowest_cer_then_wer"])

    def test_per_line_ocr_metrics_penalize_failed_line_reads(self):
        reference = {
            "human_verified": True,
            "text": "ברוך\nהבא",
            "lines": [
                {"bbox": [0, 0, 100, 20], "text": "ברוך"},
                {"bbox": [0, 30, 100, 50], "text": "הבא"},
            ],
        }
        engines = {
            "heocr": {
                "line_count_detected": 2,
                "line_count_supplied": 2,
                "line_evaluation_complete": True,
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 100, 20], "text": "ברוך"},
                    {"status": "error", "bbox": [0, 30, 100, 50], "text": ""},
                ],
            },
            "tesseract": {
                "line_evaluation_complete": True,
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 100, 20], "text": "ברוך"},
                    {"status": "success", "bbox": [0, 30, 100, 50], "text": "הבא"},
                ],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )

        heocr = result["ocr_line_engines"]["heocr_line_crops"]["text"]
        tesseract = result["ocr_line_engines"]["tesseract_line_crops"]["text"]
        self.assertAlmostEqual(heocr["cer"]["rate"], 3 / 7)
        self.assertAlmostEqual(heocr["wer"]["rate"], 0.5)
        self.assertEqual(heocr["unmatched_reference_lines"], 0)
        self.assertEqual(tesseract["cer"]["rate"], 0.0)
        self.assertEqual(tesseract["wer"]["rate"], 0.0)
        self.assertEqual(heocr["per_line"][1]["cer"]["edits"], 3)
        self.assertEqual(
            result["rankings"]["line_ocr_by_lowest_cer_then_wer"][0],
            "tesseract_line_crops",
        )

    def test_legacy_heocr_line_reports_are_not_assumed_complete(self):
        reference = {
            "text": "א\nב",
            "lines": [
                {"bbox": [0, 0, 80, 20], "text": "א"},
                {"bbox": [0, 30, 80, 50], "text": "ב"},
            ],
        }
        engines = {
            "heocr": {
                "line_count_supplied": 2,
                # A legacy report has no explicit indication that every detected line was supplied.
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 80, 20], "text": "א"},
                    {"status": "success", "bbox": [0, 30, 80, 50], "text": "ב"},
                ],
                "text_from_line_crops": "א\nב",
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        self.assertFalse(result["ocr_engines"]["heocr_line_crops"]["coverage_complete"])
        self.assertFalse(result["ocr_line_engines"]["heocr_line_crops"]["coverage_complete"])
        self.assertNotIn("heocr_line_crops", result["rankings"]["ocr_by_lowest_cer_then_wer"])
        self.assertNotIn("heocr_line_crops", result["rankings"]["line_ocr_by_lowest_cer_then_wer"])

    def test_capped_heocr_line_run_requires_explicit_partial_status(self):
        reference = {
            "text": "א\nב\nג",
            "lines": [
                {"bbox": [0, 0, 80, 20], "text": "א"},
                {"bbox": [0, 30, 80, 50], "text": "ב"},
                {"bbox": [0, 60, 80, 80], "text": "ג"},
            ],
        }
        engines = {
            "heocr": {
                "text_from_line_crops": "א\nב",
                "line_count_detected": 3,
                "line_count_supplied": 2,
                "line_crop_limit": 2,
                "line_evaluation_complete": False,
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 80, 20], "text": "א"},
                    {"status": "success", "bbox": [0, 30, 80, 50], "text": "ב"},
                ],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        self.assertFalse(result["ocr_engines"]["heocr_line_crops"]["coverage_complete"])
        self.assertFalse(result["ocr_line_engines"]["heocr_line_crops"]["coverage_complete"])
        self.assertNotIn("heocr_line_crops", result["rankings"]["ocr_by_lowest_cer_then_wer"])
        self.assertNotIn("heocr_line_crops", result["rankings"]["line_ocr_by_lowest_cer_then_wer"])

    def test_skipped_line_crop_with_bbox_makes_coverage_incomplete(self):
        reference = {
            "text": "א\nב",
            "lines": [
                {"bbox": [0, 0, 80, 20], "text": "א"},
                {"bbox": [0, 30, 80, 50], "text": "ב"},
            ],
        }
        engines = {
            "heocr": {
                "line_count_supplied": 2,
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 80, 20], "text": "א"},
                    {"status": "skipped", "bbox": [0, 30, 80, 50], "reason": "crop_missing"},
                ],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        item = result["ocr_line_engines"]["heocr_line_crops"]
        self.assertFalse(item["coverage_complete"])
        self.assertEqual(item["text"]["not_evaluated_reference_lines"], 1)
        self.assertEqual(item["text"]["unmatched_reference_lines"], 0)
        self.assertEqual(result["rankings"]["line_ocr_by_lowest_cer_then_wer"], [])

    def test_missing_line_crop_geometry_is_not_scored_as_an_ocr_failure(self):
        reference = {
            "text": "א\nב",
            "lines": [
                {"bbox": [0, 0, 80, 20], "text": "א"},
                {"bbox": [0, 30, 80, 50], "text": "ב"},
            ],
        }
        engines = {
            "heocr": {
                "line_count_supplied": 2,
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 80, 20], "text": "א"},
                    {"status": "skipped", "reason": "crop_missing"},
                ],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        item = result["ocr_line_engines"]["heocr_line_crops"]

        self.assertFalse(item["coverage_complete"])
        self.assertEqual(item["text"]["not_evaluated_reference_lines"], 1)
        self.assertEqual(item["text"]["cer"]["rate"], 0.0)
        self.assertEqual(item["line_detection"]["status"], "partial_not_comparable")
        self.assertEqual(result["rankings"]["line_ocr_by_lowest_cer_then_wer"], [])

    def test_capped_ocr_line_run_is_partial_and_excluded_from_ranking(self):
        reference = {
            "text": "ראשון\nשני\nשלישי",
            "lines": [
                {"bbox": [0, 0, 100, 20], "text": "ראשון"},
                {"bbox": [0, 30, 100, 50], "text": "שני"},
                {"bbox": [0, 60, 100, 80], "text": "שלישי"},
            ],
        }
        engines = {
            "tesseract": {
                "line_evaluation_complete": False,
                "line_text_preview": "ראשון בלבד",
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 100, 20], "text": "ראשון"},
                ],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        item = result["ocr_line_engines"]["tesseract_line_crops"]
        self.assertFalse(item["coverage_complete"])
        self.assertEqual(item["text"]["status"], "partially_evaluated")
        self.assertEqual(item["text"]["not_evaluated_reference_lines"], 2)
        self.assertEqual(item["text"]["cer"]["rate"], 0.0)
        self.assertEqual(item["line_detection"]["status"], "partial_not_comparable")
        self.assertNotIn("tesseract_line_crops", result["rankings"]["line_ocr_by_lowest_cer_then_wer"])
        document_item = result["ocr_engines"]["tesseract_line_crops"]
        self.assertFalse(document_item["coverage_complete"])
        self.assertNotIn("tesseract_line_crops", result["rankings"]["ocr_by_lowest_cer_then_wer"])
        page = _render_html_report({"multi_engine_benchmark": result})
        self.assertIn("חלקי", page)

    def test_per_line_metrics_require_text_on_every_reference_line(self):
        reference = {
            "text": "תמלול",
            "lines": [
                {"bbox": [0, 0, 80, 20]},
            ],
        }
        engines = {
            "heocr": {
                "line_reads": [{"status": "success", "bbox": [0, 0, 80, 20], "text": "תמלול"}],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        self.assertEqual(
            result["ocr_line_engines"]["heocr_line_crops"]["text"]["status"],
            "not_available",
        )

    def test_legacy_tesseract_line_records_are_not_assumed_complete(self):
        reference = {
            "text": "א\nב",
            "lines": [
                {"bbox": [0, 0, 80, 20], "text": "א"},
                {"bbox": [0, 30, 80, 50], "text": "ב"},
            ],
        }
        engines = {
            "tesseract": {
                # Older results.json files may only have the old limited crop list.
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 80, 20], "text": "א"},
                ],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        self.assertFalse(result["ocr_engines"]["tesseract_line_crops"]["coverage_complete"])
        self.assertFalse(result["ocr_line_engines"]["tesseract_line_crops"]["coverage_complete"])
        self.assertNotIn("tesseract_line_crops", result["rankings"]["ocr_by_lowest_cer_then_wer"])
        self.assertNotIn("tesseract_line_crops", result["rankings"]["line_ocr_by_lowest_cer_then_wer"])

    def test_full_tesseract_line_records_replace_truncated_preview(self):
        full_text = "א" * 7000
        reference = {
            "text": full_text,
            "lines": [{"bbox": [0, 0, 100, 20], "text": full_text}],
        }
        engines = {
            "tesseract": {
                "line_evaluation_complete": True,
                "line_text_preview": "א" * 6000,
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 100, 20], "text": full_text},
                ],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        item = result["ocr_engines"]["tesseract_line_crops"]
        self.assertEqual(item["character_count"], 7000)
        self.assertEqual(item["cer"]["rate"], 0.0)
        self.assertTrue(item["coverage_complete"])

    def test_html_report_lists_extra_ocr_line_detections(self):
        reference = {
            "human_verified": True,
            "text": "שלום",
            "lines": [{"bbox": [0, 0, 100, 20], "text": "שלום"}],
        }
        engines = {
            "heocr": {
                "line_evaluation_complete": True,
                "line_count_detected": 2,
                "line_count_supplied": 2,
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 100, 20], "text": "שלום"},
                    {"status": "success", "bbox": [200, 0, 300, 20], "text": "עוד"},
                ],
                "text_from_line_crops": "שלום\nעוד",
            },
        }
        benchmark = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        result = {"multi_engine_benchmark": benchmark}
        line_text = benchmark["ocr_line_engines"]["heocr_line_crops"]["text"]

        self.assertEqual(line_text["unmatched_prediction_indices"], [1])
        page = _render_html_report(result)
        self.assertIn("זיהוי עודף", page)
        self.assertIn("<td>—</td><td>זיהוי עודף</td>", page)

    def test_multi_engine_report_contains_metrics_but_not_transcripts(self):
        reference = {"text": "תמלול אמת", "lines": []}
        engines = {
            "heocr": {"text_from_line_crops": "תמלול סודי"},
            "kitav_local_segmentation": {"predictions": []},
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        encoded = str(result)

        self.assertNotIn("תמלול אמת", encoded)
        self.assertNotIn("תמלול סודי", encoded)
        self.assertIn("cer", encoded)
        self.assertIn("line_detection_engines", encoded)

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

    def test_reading_order_metrics_separate_geometry_from_order(self):
        reference = [
            {"bbox": [0, 0, 100, 20], "reading_order": 0},
            {"bbox": [0, 30, 100, 50], "reading_order": 1},
            {"bbox": [0, 60, 100, 80], "reading_order": 2},
        ]
        correct = [
            {"bbox": [0, 0, 100, 20], "reading_order": 0},
            {"bbox": [0, 30, 100, 50], "reading_order": 1},
            {"bbox": [0, 60, 100, 80], "reading_order": 2},
        ]
        reversed_order = [
            {"bbox": [0, 60, 100, 80], "reading_order": 0},
            {"bbox": [0, 30, 100, 50], "reading_order": 1},
            {"bbox": [0, 0, 100, 20], "reading_order": 2},
        ]
        reversed_matches = [
            {"reference_index": 0, "prediction_index": 2, "bbox_iou": 1.0},
            {"reference_index": 1, "prediction_index": 1, "bbox_iou": 1.0},
            {"reference_index": 2, "prediction_index": 0, "bbox_iou": 1.0},
        ]
        correct_matches = [
            {"reference_index": i, "prediction_index": i, "bbox_iou": 1.0}
            for i in range(3)
        ]
        good = reading_order_metrics(reference, correct, correct_matches)
        bad = reading_order_metrics(reference, reversed_order, reversed_matches)

        self.assertEqual(good["accuracy"], 1.0)
        self.assertEqual(good["concordant_pairs"], 3)
        self.assertEqual(bad["accuracy"], 0.0)
        self.assertEqual(bad["discordant_pairs"], 3)
        self.assertEqual(line_detection_metrics(reference, reversed_order)["f1"], 1.0)

    def test_predicted_reading_order_ties_are_counted_as_errors(self):
        reference = [
            {"bbox": [0, 0, 100, 20], "reading_order": 0},
            {"bbox": [0, 30, 100, 50], "reading_order": 1},
        ]
        prediction = [
            {"bbox": [0, 0, 100, 20], "reading_order": 0},
            {"bbox": [0, 30, 100, 50], "reading_order": 0},
        ]
        result = reading_order_metrics(
            reference, prediction,
            [
                {"reference_index": 0, "prediction_index": 0},
                {"reference_index": 1, "prediction_index": 1},
            ],
        )
        self.assertEqual(result["predicted_ties"], 1)
        self.assertEqual(result["comparable_pairs"], 1)
        self.assertEqual(result["accuracy"], 0.0)

    def test_reading_order_metrics_report_unavailable_for_one_line(self):
        result = reading_order_metrics(
            [{"bbox": [0, 0, 100, 20]}],
            [{"bbox": [0, 0, 100, 20]}],
            [{"reference_index": 0, "prediction_index": 0}],
        )
        self.assertEqual(result["status"], "not_available")
        self.assertIsNone(result["accuracy"])
        self.assertEqual(result["matched_lines"], 1)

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

    def test_html_report_is_readable_and_does_not_expose_transcript_text(self):
        reference = {
            "human_verified": True,
            "text": "טקסט סודי של מסמך",
            "lines": [{"bbox": [0, 0, 100, 20], "text": "טקסט סודי"}],
        }
        engines = {
            "automatic_selection": {"selected_engine": "hybrid_multiview"},
            "heocr": {
                "text_from_line_crops": "תוצאה פרטית",
                "line_reads": [{"bbox": [0, 0, 100, 20], "text": "תוצאה פרטית", "status": "success"}],
            },
            "kitav_hybrid_segmentation": {"predictions": [{"bbox": [0, 0, 100, 20]}]},
        }
        result = {
            "schema": "kitav.evaluation.result.v1",
            "source_identity": {"status": "verified_match"},
            "multi_engine_benchmark": _benchmark_all_engines(
                reference, engines, iou_threshold=0.5, ignore_whitespace=False
            ),
        }
        page = _render_html_report(result)

        self.assertIn("דוח הערכה", page)
        self.assertIn("השוואת זיהוי טקסט", page)
        self.assertIn("השוואת חלוקת שורות", page)
        self.assertIn("השוואת OCR לפי שורה", page)
        self.assertIn("פירוט שגיאות לפי שורה", page)
        self.assertIn("תמלול", page)
        self.assertNotIn("טקסט סודי של מסמך", page)
        self.assertNotIn("תוצאה פרטית", page)

        from html.parser import HTMLParser

        class TableCellValidator(HTMLParser):
            def __init__(self):
                super().__init__()
                self.open_cells = 0
                self.closed_cells = 0

            def handle_starttag(self, tag, attrs):
                if tag == "td":
                    self.open_cells += 1

            def handle_endtag(self, tag):
                if tag == "td":
                    self.closed_cells += 1

        validator = TableCellValidator()
        validator.feed(page)
        self.assertEqual(validator.open_cells, validator.closed_cells)

    def test_cli_accepts_html_output_path_and_keeps_json_sidecar(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference_path = root / "reference.json"
            prediction_path = root / "prediction.json"
            html_path = root / "report.html"
            json_path = root / "report.json"
            reference_path.write_text(json.dumps({"text": "שלום"}), encoding="utf-8")
            prediction_path.write_text(json.dumps({"text": "שלום"}), encoding="utf-8")

            output = StringIO()
            with redirect_stdout(output):
                exit_code = evaluation_main([
                    str(reference_path), str(prediction_path), "--output", str(html_path)
                ])

            self.assertEqual(exit_code, 0)
            self.assertIn("<!doctype html>", html_path.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(json_path.read_text(encoding="utf-8"))["schema"],
                             "kitav.evaluation.result.v1")
            response = json.loads(output.getvalue())
            self.assertEqual(response["html_report"], str(html_path.resolve()))
            self.assertEqual(response["report"], str(json_path.resolve()))

    def test_html_report_displays_verified_oriented_source_dimensions(self):
        result = {
            "source_identity": {
                "status": "verified_match",
                "dimensions": {
                    "status": "verified_match",
                    "reference": {"width": 1200, "height": 1600},
                    "prediction": {"width": 1200, "height": 1600},
                    "coordinate_space": "exif_transposed_image_pixels",
                },
            },
        }
        page = _render_html_report(result)
        self.assertIn("ממדי התמונה תואמים", page)
        self.assertIn("1200×1600", page)

    def test_html_report_shows_engine_fingerprints_and_partial_line_status(self):
        reference = {
            "text": "ברוך\nהבא",
            "lines": [
                {"bbox": [0, 0, 100, 20], "text": "ברוך"},
                {"bbox": [0, 30, 100, 50], "text": "הבא"},
            ],
        }
        engines = {
            "heocr": {
                "version": "0.4.22",
                "model_inventory": {
                    "handwriting_line_reader": {
                        "status": "verified",
                        "sha256": "a" * 64,
                        "expected_sha256": "a" * 64,
                    },
                },
                "line_count_detected": 2,
                "line_count_supplied": 1,
                "line_evaluation_complete": False,
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 100, 20], "text": "ברוך"},
                ],
                "text_from_line_crops": "ברוך",
            },
        }
        result = {
            "multi_engine_benchmark": _benchmark_all_engines(
                reference, engines, iou_threshold=0.5, ignore_whitespace=False,
                project_version="0.4.6",
            ),
        }
        page = _render_html_report(result)

        self.assertIn("0.4.22", page)
        self.assertIn("handwriting_line_reader", page)
        self.assertIn("OCR line crops were explicitly capped", page)
        self.assertIn("חלקי", page)

        from html.parser import HTMLParser

        class CellValidator(HTMLParser):
            def __init__(self):
                super().__init__()
                self.open_cells = 0
                self.closed_cells = 0

            def handle_starttag(self, tag, attrs):
                if tag in {"td", "th"}:
                    self.open_cells += 1

            def handle_endtag(self, tag):
                if tag in {"td", "th"}:
                    self.closed_cells += 1

        validator = CellValidator()
        validator.feed(page)
        self.assertEqual(validator.open_cells, validator.closed_cells)

    def test_html_report_does_not_call_missing_line_metrics_zero(self):
        page = _render_html_report({
            "text": {
                "cer": {"defined": True, "rate": 0.0},
                "wer": {"defined": True, "rate": 0.0},
            },
            "line_detection": {
                "status": "not_available",
                "reason": "both JSON objects must include a lines array",
            },
        })
        self.assertIn("לא זמין — לא סופקו תיבות שורות", page)
        self.assertNotIn("Line F1: <b>0.00%</b>", page)

    def test_cli_writes_json_and_readable_html_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference_path = root / "reference.json"
            prediction_path = root / "prediction.json"
            report_path = root / "evaluation.json"
            reference_path.write_text(
                json.dumps({"text": "שלום", "lines": [[0, 0, 100, 20]]}, ensure_ascii=False),
                encoding="utf-8",
            )
            prediction_path.write_text(
                json.dumps({"text": "שלום", "lines": [[0, 0, 100, 20]]}, ensure_ascii=False),
                encoding="utf-8",
            )

            output = StringIO()
            with redirect_stdout(output):
                exit_code = evaluation_main([
                    str(reference_path), str(prediction_path), "--output", str(report_path)
                ])

            html_path = report_path.with_suffix(".html")
            self.assertEqual(exit_code, 0)
            self.assertTrue(report_path.is_file())
            self.assertTrue(html_path.is_file())
            response = json.loads(output.getvalue())
            self.assertEqual(response["report"], str(report_path.resolve()))
            self.assertEqual(response["html_report"], str(html_path.resolve()))
            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("דוח הערכה", html_text)
            self.assertIn("Line F1: <b>100.00%</b>", html_text)

    def test_direct_document_evaluation_includes_reading_order_metric(self):
        reference = {
            "text": "א\nב",
            "lines": [
                {"bbox": [0, 0, 100, 20], "reading_order": 0},
                {"bbox": [0, 30, 100, 50], "reading_order": 1},
            ],
        }
        prediction = {
            "text": "א\nב",
            "lines": [
                {"bbox": [0, 30, 100, 50], "reading_order": 0},
                {"bbox": [0, 0, 100, 20], "reading_order": 1},
            ],
        }
        result = evaluate_document_payloads(reference, prediction)
        self.assertEqual(result["line_detection"]["f1"], 1.0)
        self.assertEqual(result["line_detection"]["reading_order"]["accuracy"], 0.0)

    def test_html_document_ocr_rates_are_rendered_from_top_level_metrics(self):
        reference = {
            "human_verified": True,
            "text": "אבג",
            "lines": [{"bbox": [0, 0, 100, 20]}],
        }
        engines = {
            "heocr": {"whole_page": {"text": "א"}},
        }
        benchmark = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        page = _render_html_report({"multi_engine_benchmark": benchmark})

        ocr_section = page.split("השוואת זיהוי טקסט", 1)[1].split("</section>", 1)[0]
        self.assertIn("<td>66.67%</td><td>100.00%</td>", ocr_section)

    def test_missing_segmentation_status_is_not_assumed_to_be_successful(self):
        reference = {
            "human_verified": True,
            "text": "ראשון שני",
            "lines": [
                {"bbox": [0, 0, 100, 20]},
                {"bbox": [0, 30, 100, 50]},
            ],
        }
        engines = {
            "kitav_local_segmentation": {
                "predictions": [
                    {"bbox": [0, 0, 100, 20]},
                    {"bbox": [0, 30, 100, 50]},
                ],
            },
        }
        benchmark = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )

        item = benchmark["line_detection_engines"]["kitav_local"]
        self.assertEqual(item["f1"], 1.0)
        self.assertFalse(item["coverage_complete"])
        self.assertNotIn("kitav_local", benchmark["rankings"]["line_detection_by_highest_f1"])

    def test_unverified_reference_shows_metrics_but_has_no_rankings(self):
        reference = {
            "text": "שלום",
            "lines": [{"bbox": [0, 0, 100, 20]}],
        }
        engines = {
            "kitav_local_segmentation": {
                "status": "success",
                "predictions": [{"bbox": [0, 0, 100, 20]}],
            },
            "heocr": {
                "whole_page": {"text": "שלום"},
            },
        }
        benchmark = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )

        self.assertEqual(benchmark["ocr_engines"]["heocr_whole_page"]["cer"]["rate"], 0.0)
        self.assertEqual(benchmark["line_detection_engines"]["kitav_local"]["f1"], 1.0)
        self.assertEqual(benchmark["rankings"]["ocr_by_lowest_cer_then_wer"], [])
        self.assertEqual(benchmark["rankings"]["line_detection_by_highest_f1"], [])
        self.assertEqual(benchmark["rankings"]["line_ocr_by_lowest_cer_then_wer"], [])
        self.assertEqual(benchmark["rankings"]["reading_order_by_highest_accuracy"], [])

    def test_success_status_does_not_hide_missing_segmentation_geometry(self):
        reference = {
            "human_verified": True,
            "text": "ראשון שני",
            "lines": [
                {"bbox": [0, 0, 100, 20]},
                {"bbox": [0, 30, 100, 50]},
            ],
        }
        engines = {
            "kitav_hybrid_segmentation": {
                "status": "success",
                "predictions": [
                    {"bbox": [0, 0, 100, 20]},
                    {"id": "missing_box"},
                ],
            },
            "kitav_local_segmentation": {
                "status": "success",
                "predictions": [
                    {"bbox": [0, 0, 100, 20]},
                    {"bbox": [0, 30, 100, 50]},
                ],
            },
            "r4d": {
                "status": "success",
                "geometry": {
                    "lines": [
                        {"bbox": [0, 0, 100, 20]},
                        {"id": "missing_geometry"},
                    ],
                },
            },
        }
        benchmark = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )

        hybrid = benchmark["line_detection_engines"]["kitav_hybrid"]
        r4d = benchmark["line_detection_engines"]["r4d_geometry"]
        self.assertFalse(hybrid["coverage_complete"])
        self.assertFalse(r4d["coverage_complete"])
        self.assertEqual(hybrid["ignored_records_without_geometry"], 1)
        self.assertEqual(r4d["ignored_records_without_geometry"], 1)
        self.assertEqual(
            benchmark["rankings"]["line_detection_by_highest_f1"],
            ["kitav_local"],
        )

    def test_extra_malformed_ocr_line_record_makes_coverage_incomplete(self):
        reference = {
            "human_verified": True,
            "text": "ברוך הבא",
            "lines": [
                {"bbox": [0, 0, 100, 20], "text": "ברוך"},
                {"bbox": [0, 30, 100, 50], "text": "הבא"},
            ],
        }
        engines = {
            "heocr": {
                "line_evaluation_complete": True,
                "line_count_supplied": 2,
                "line_reads": [
                    {"status": "success", "bbox": [0, 0, 100, 20], "text": "ברוך"},
                    {"status": "success", "bbox": [0, 30, 100, 50], "text": "הבא"},
                    {"status": "error", "text": ""},
                ],
                "text_from_line_crops": "ברוך\nהבא",
            },
        }
        benchmark = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        item = benchmark["ocr_line_engines"]["heocr_line_crops"]

        self.assertFalse(item["coverage_complete"])
        self.assertNotIn("heocr_line_crops", benchmark["rankings"]["line_ocr_by_lowest_cer_then_wer"])

    def test_document_evaluation_omits_private_text_from_result(self):
        reference = {"text": "תמלול אמת", "lines": [[0, 0, 100, 20]]}
        prediction = {"text": "תמלול שגוי", "lines": [[0, 0, 90, 20]]}
        result = evaluate_document_payloads(reference, prediction)
        encoded = str(result)
        self.assertNotIn("תמלול אמת", encoded)
        self.assertNotIn("תמלול שגוי", encoded)
        self.assertIn("cer", result["text"])
        self.assertIn("f1", result["line_detection"])


    def test_kraken73_is_compared_as_separate_reader_on_same_kitav_crops(self):
        reference = {
            "human_verified": True,
            "text": "שלום עולם",
            "lines": [
                {"bbox": [0, 0, 120, 24], "reading_order": 0, "text": "שלום"},
                {"bbox": [0, 30, 120, 54], "reading_order": 1, "text": "עולם"},
            ],
        }
        engines = {
            "kitav_hybrid_segmentation": {
                "status": "success",
                "predictions": [
                    {"bbox": [0, 0, 120, 24]},
                    {"bbox": [0, 30, 120, 54]},
                ],
            },
            "kraken73": {
                "status": "success",
                "kraken_version": "7.3",
                "model": "PP-OCRv6 medium",
                "model_md5": "e" * 32,
                "model_sha256": "f" * 64,
                "line_count_supplied": 2,
                "line_evaluation_complete": True,
                "text_from_line_crops": "שלום\\nעולם",
                "line_reads": [
                    {"index": 1, "bbox": [0, 0, 120, 24], "text": "שלום", "status": "success"},
                    {"index": 2, "bbox": [0, 30, 120, 54], "text": "עולם", "status": "success"},
                ],
            },
        }
        result = _benchmark_all_engines(
            reference, engines, iou_threshold=0.5, ignore_whitespace=False
        )
        self.assertIn("kraken73_line_crops", result["ocr_engines"])
        self.assertEqual(result["ocr_engines"]["kraken73_line_crops"]["cer"]["rate"], 0.0)
        self.assertIn("kraken73_line_crops", result["ocr_line_engines"])
        self.assertEqual(result["ocr_line_engines"]["kraken73_line_crops"]["text"]["cer"]["rate"], 0.0)
        self.assertTrue(result["ocr_line_engines"]["kraken73_line_crops"]["coverage_complete"])
        metadata = result["ocr_engines"]["kraken73_line_crops"]["engine_metadata"]["reader"]
        self.assertEqual(metadata["kraken_version"], "7.3")
        self.assertEqual(metadata["model"], "PP-OCRv6 medium")


if __name__ == "__main__":
    unittest.main()
