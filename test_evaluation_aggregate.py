from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from kitav_engine.evaluation.aggregate import (
    aggregate_reports,
    main as aggregate_main,
    render_aggregate_html,
)


def _metric(edits: int, units: int) -> dict:
    return {
        "rate": edits / units if units else None,
        "edits": edits,
        "reference_units": units,
        "defined": units > 0,
    }


def _report(
    *,
    human_verified: bool,
    chars: int,
    tesseract_edits: int,
    tesseract_units: int,
    line_tp: int,
    line_fp: int,
    line_fn: int,
    heocr_line_edits: int,
    heocr_line_units: int,
    heocr_line_complete: bool = True,
    capped_line_edits: int = 0,
    capped_line_units: int = 100,
    capped_line_complete: bool = True,
    include_hybrid: bool = True,
) -> dict:
    return {
        "source_identity": {"status": "verified_match", "same_source_verified": True},
        "multi_engine_benchmark": {
            "reference": {
                "human_verified": human_verified,
                "character_count": chars,
                "line_count": 10,
            },
            "ocr_engines": {
                "tesseract_page_psm_6": {
                    "source": "tesseract.page_psm_6",
                    "coverage_complete": True,
                    "character_count": chars,
                    "cer": _metric(tesseract_edits, tesseract_units),
                    "wer": _metric(0, 10),
                },
            },
            "line_detection_engines": {
                **({
                    "kitav_local": {
                        "source": "kitav_local_segmentation.predictions",
                        "iou_threshold": 0.5,
                        "reference_lines": 10,
                        "predicted_lines": line_tp + line_fp,
                        "coverage_complete": True,
                        "true_positive": line_tp,
                        "false_positive": line_fp,
                        "false_negative": line_fn,
                    },
                } if include_hybrid else {}),
            },
            "ocr_line_engines": {
                "heocr_line_crops": {
                    "source": "heocr.line_reads",
                    "coverage_complete": heocr_line_complete,
                    "text": {
                        "status": "evaluated",
                        "cer": _metric(heocr_line_edits, heocr_line_units),
                        "wer": _metric(0, 10),
                        "matched_reference_lines": 10,
                        "unmatched_reference_lines": 0,
                    },
                },
                "tesseract_capped": {
                    "source": "tesseract.line_reads",
                    "coverage_complete": capped_line_complete,
                    "text": {
                        "status": "evaluated" if capped_line_complete else "partially_evaluated",
                        "cer": _metric(capped_line_edits, capped_line_units),
                        "wer": _metric(0, 10),
                        "matched_reference_lines": 10,
                        "unmatched_reference_lines": 0,
                    },
                },
            },
        },
    }


class AggregateEvaluationTests(unittest.TestCase):
    def test_uses_micro_average_and_excludes_unverified_pages(self):
        reports = [
            _report(
                human_verified=True, chars=100,
                tesseract_edits=10, tesseract_units=100,
                line_tp=2, line_fp=1, line_fn=0,
                heocr_line_edits=5, heocr_line_units=100,
            ),
            _report(
                human_verified=True, chars=900,
                tesseract_edits=0, tesseract_units=900,
                line_tp=8, line_fp=0, line_fn=2,
                heocr_line_edits=0, heocr_line_units=900,
                capped_line_complete=False,
            ),
            _report(
                human_verified=False, chars=1000,
                tesseract_edits=1000, tesseract_units=1000,
                line_tp=0, line_fp=10, line_fn=10,
                heocr_line_edits=1000, heocr_line_units=1000,
            ),
        ]

        result = aggregate_reports(reports, ["page_a", "page_b", "unverified_page"])

        self.assertEqual(result["document_count"], 3)
        self.assertEqual(result["metric_page_count"], 2)
        self.assertEqual(result["reference"]["human_verified_pages"], 2)
        self.assertEqual(result["reference"]["pages_not_marked_human_verified_excluded"], 1)

        tesseract = result["ocr_engines"]["tesseract_page_psm_6"]
        self.assertAlmostEqual(tesseract["cer"]["rate"], 0.01)
        self.assertEqual(tesseract["cer"]["edits"], 10)
        self.assertEqual(tesseract["cer"]["reference_units"], 1000)
        self.assertEqual(tesseract["pages_full_coverage"], 2)
        self.assertEqual(tesseract["pages_expected"], 2)
        self.assertEqual(tesseract["pages_missing"], 0)
        self.assertEqual(result["rankings"]["ocr_by_lowest_cer_then_wer"][0], "tesseract_page_psm_6")

        lines = result["line_detection_engines"]["kitav_local"]
        self.assertEqual(lines["true_positive"], 10)
        self.assertEqual(lines["false_positive"], 1)
        self.assertEqual(lines["false_negative"], 2)
        self.assertAlmostEqual(lines["precision"], 10 / 11)
        self.assertAlmostEqual(lines["recall"], 10 / 12)
        self.assertAlmostEqual(lines["f1"], 20 / 23)

        heocr_line = result["ocr_line_engines"]["heocr_line_crops"]
        self.assertAlmostEqual(heocr_line["cer"]["rate"], 0.005)
        self.assertEqual(heocr_line["pages_with_line_text_reference"], 2)
        self.assertEqual(result["rankings"]["line_ocr_by_lowest_cer_then_wer"][0], "heocr_line_crops")

        capped = result["ocr_line_engines"]["tesseract_capped"]
        self.assertEqual(capped["pages_partial_or_unknown"], 1)
        self.assertEqual(capped["pages_full_coverage"], 1)
        self.assertNotIn("tesseract_capped", result["rankings"]["line_ocr_by_lowest_cer_then_wer"])

    def test_legacy_line_report_without_coverage_flag_is_not_assumed_complete(self):
        report = _report(
            human_verified=True, chars=100,
            tesseract_edits=0, tesseract_units=100,
            line_tp=10, line_fp=0, line_fn=0,
            heocr_line_edits=0, heocr_line_units=100,
        )
        del report["multi_engine_benchmark"]["line_detection_engines"]["kitav_local"]["coverage_complete"]

        result = aggregate_reports([report], ["legacy_report"])
        item = result["line_detection_engines"]["kitav_local"]

        self.assertEqual(item["pages_present"], 1)
        self.assertEqual(item["pages_full_coverage"], 0)
        self.assertEqual(item["pages_partial"], 1)
        self.assertIsNone(item["f1"])
        self.assertNotIn("kitav_local", result["rankings"]["line_detection_by_highest_f1"])

    def test_human_verified_page_without_computed_source_identity_is_excluded(self):
        report = _report(
            human_verified=True, chars=100,
            tesseract_edits=1, tesseract_units=100,
            line_tp=10, line_fp=0, line_fn=0,
            heocr_line_edits=1, heocr_line_units=100,
        )
        report["source_identity"] = {
            "status": "expected_hash_matches_run",
            "same_source_verified": False,
            "prediction_sha256": "a" * 64,
        }

        result = aggregate_reports([report], ["page_without_computed_hash"])

        self.assertEqual(result["metric_page_count"], 0)
        self.assertEqual(result["reference"]["human_verified_pages"], 1)
        self.assertEqual(result["reference"]["human_verified_pages_excluded_unverified_source"], 1)
        self.assertEqual(result["source_identity"]["expected_hash_matches_run_pages"], 1)
        self.assertEqual(result["ocr_engines"], {})
        self.assertFalse(result["documents"][0]["included_in_aggregate_metrics"])

    def test_cli_uses_parent_folder_names_for_repeated_evaluation_json_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = []
            for page_name in ("page_a", "page_b"):
                folder = root / page_name
                folder.mkdir()
                path = folder / "evaluation.json"
                path.write_text(
                    json.dumps(_report(
                        human_verified=True, chars=20,
                        tesseract_edits=0, tesseract_units=20,
                        line_tp=2, line_fp=0, line_fn=0,
                        heocr_line_edits=0, heocr_line_units=20,
                    )),
                    encoding="utf-8",
                )
                paths.append(path)

            stdout = StringIO()
            with redirect_stdout(stdout):
                result = aggregate_main([*(str(path) for path in paths), "--output", str(root / "aggregate.json")])

            self.assertEqual(result, 0)
            payload = json.loads((root / "aggregate.json").read_text(encoding="utf-8"))
            self.assertEqual([item["name"] for item in payload["documents"]], [
                "page_a/evaluation", "page_b/evaluation",
            ])

    def test_duplicate_source_images_are_rejected(self):
        first = _report(
            human_verified=True, chars=100,
            tesseract_edits=1, tesseract_units=100,
            line_tp=10, line_fp=0, line_fn=0,
            heocr_line_edits=1, heocr_line_units=100,
        )
        second = _report(
            human_verified=True, chars=100,
            tesseract_edits=1, tesseract_units=100,
            line_tp=10, line_fp=0, line_fn=0,
            heocr_line_edits=1, heocr_line_units=100,
        )
        first["source_identity"]["prediction_sha256"] = "b" * 64
        second["source_identity"]["prediction_sha256"] = "B" * 64

        with self.assertRaisesRegex(ValueError, "same source image appears"):
            aggregate_reports([first, second])

    def test_reading_order_is_micro_averaged_and_ranked_separately(self):
        reports = [
            _report(
                human_verified=True, chars=100,
                tesseract_edits=0, tesseract_units=100,
                line_tp=10, line_fp=0, line_fn=0,
                heocr_line_edits=0, heocr_line_units=100,
            ),
            _report(
                human_verified=True, chars=100,
                tesseract_edits=0, tesseract_units=100,
                line_tp=10, line_fp=0, line_fn=0,
                heocr_line_edits=0, heocr_line_units=100,
            ),
        ]
        for report in reports:
            detection = report["multi_engine_benchmark"]["line_detection_engines"]["kitav_local"]
            detection["coverage_complete"] = True
            detection["reference_lines"] = 10

        reports[0]["multi_engine_benchmark"]["line_detection_engines"]["kitav_local"]["reading_order"] = {
            "matched_lines": 10,
            "concordant_pairs": 3, "discordant_pairs": 0,
            "predicted_ties": 0, "reference_ties": 0, "comparable_pairs": 3,
        }
        reports[1]["multi_engine_benchmark"]["line_detection_engines"]["kitav_local"]["reading_order"] = {
            "matched_lines": 10,
            "concordant_pairs": 1, "discordant_pairs": 2,
            "predicted_ties": 0, "reference_ties": 0, "comparable_pairs": 3,
        }

        result = aggregate_reports(reports, ["page_a", "page_b"])
        order = result["line_detection_engines"]["kitav_local"]["reading_order"]
        self.assertEqual(order["concordant_pairs"], 4)
        self.assertEqual(order["discordant_pairs"], 2)
        self.assertAlmostEqual(order["accuracy"], 2 / 3)
        self.assertEqual(order["pages_eligible_for_order"], 2)
        self.assertEqual(order["pages_with_order_pairs"], 2)
        self.assertEqual(
            result["rankings"]["reading_order_by_highest_accuracy"],
            ["kitav_local"],
        )
        page = render_aggregate_html(result)
        self.assertIn("סדר קריאה", page)
        self.assertIn("66.67%", page)

    def test_reading_order_ranking_excludes_eligible_pages_without_pairs(self):
        reports = [
            _report(
                human_verified=True, chars=100,
                tesseract_edits=0, tesseract_units=100,
                line_tp=10, line_fp=0, line_fn=0,
                heocr_line_edits=0, heocr_line_units=100,
            ),
            _report(
                human_verified=True, chars=100,
                tesseract_edits=0, tesseract_units=100,
                line_tp=1, line_fp=0, line_fn=9,
                heocr_line_edits=0, heocr_line_units=100,
            ),
        ]
        reports[0]["multi_engine_benchmark"]["line_detection_engines"]["kitav_local"]["reading_order"] = {
            "matched_lines": 10,
            "concordant_pairs": 6, "discordant_pairs": 0,
            "predicted_ties": 0, "reference_ties": 0, "comparable_pairs": 6,
        }
        reports[1]["multi_engine_benchmark"]["line_detection_engines"]["kitav_local"]["reading_order"] = {
            "matched_lines": 10,
            "concordant_pairs": 0, "discordant_pairs": 0,
            "predicted_ties": 0, "reference_ties": 0, "comparable_pairs": 0,
        }

        result = aggregate_reports(reports, ["complete_order", "missing_order"])
        order = result["line_detection_engines"]["kitav_local"]["reading_order"]

        self.assertEqual(order["pages_eligible_for_order"], 2)
        self.assertEqual(order["pages_with_order_pairs"], 1)
        self.assertEqual(order["pages_without_order_pairs"], 1)
        self.assertNotIn("kitav_local", result["rankings"]["reading_order_by_highest_accuracy"])

    def test_single_line_documents_do_not_block_order_ranking(self):
        reports = [
            _report(
                human_verified=True, chars=100,
                tesseract_edits=0, tesseract_units=100,
                line_tp=10, line_fp=0, line_fn=0,
                heocr_line_edits=0, heocr_line_units=100,
            ),
            _report(
                human_verified=True, chars=10,
                tesseract_edits=0, tesseract_units=10,
                line_tp=1, line_fp=0, line_fn=0,
                heocr_line_edits=0, heocr_line_units=10,
            ),
        ]
        reports[0]["multi_engine_benchmark"]["line_detection_engines"]["kitav_local"]["reading_order"] = {
            "matched_lines": 10,
            "concordant_pairs": 4, "discordant_pairs": 1,
            "predicted_ties": 0, "reference_ties": 0, "comparable_pairs": 5,
        }
        reports[1]["multi_engine_benchmark"]["reference"]["line_count"] = 1
        reports[1]["multi_engine_benchmark"]["line_detection_engines"]["kitav_local"]["reference_lines"] = 1
        reports[1]["multi_engine_benchmark"]["line_detection_engines"]["kitav_local"]["reading_order"] = {
            "matched_lines": 1,
            "concordant_pairs": 0, "discordant_pairs": 0,
            "predicted_ties": 0, "reference_ties": 0, "comparable_pairs": 0,
        }

        result = aggregate_reports(reports, ["multi_line_page", "single_line_page"])
        order = result["line_detection_engines"]["kitav_local"]["reading_order"]

        self.assertEqual(order["pages_eligible_for_order"], 1)
        self.assertEqual(order["pages_with_order_pairs"], 1)
        self.assertEqual(order["pages_without_order_pairs"], 0)
        self.assertEqual(result["rankings"]["reading_order_by_highest_accuracy"], ["kitav_local"])

    def test_reading_order_ranking_excludes_pages_with_unmatched_reference_lines(self):
        reports = [
            _report(
                human_verified=True, chars=100,
                tesseract_edits=0, tesseract_units=100,
                line_tp=10, line_fp=0, line_fn=0,
                heocr_line_edits=0, heocr_line_units=100,
            ),
            _report(
                human_verified=True, chars=100,
                tesseract_edits=0, tesseract_units=100,
                line_tp=2, line_fp=0, line_fn=8,
                heocr_line_edits=0, heocr_line_units=100,
            ),
        ]
        reports[0]["multi_engine_benchmark"]["line_detection_engines"]["kitav_local"]["reading_order"] = {
            "matched_lines": 10,
            "concordant_pairs": 20, "discordant_pairs": 0,
            "predicted_ties": 0, "reference_ties": 0, "comparable_pairs": 20,
        }
        reports[1]["multi_engine_benchmark"]["line_detection_engines"]["kitav_local"]["reading_order"] = {
            "matched_lines": 2,
            "concordant_pairs": 1, "discordant_pairs": 0,
            "predicted_ties": 0, "reference_ties": 0, "comparable_pairs": 1,
        }

        result = aggregate_reports(reports, ["complete_page", "partially_detected_page"])
        order = result["line_detection_engines"]["kitav_local"]["reading_order"]

        self.assertEqual(order["pages_eligible_for_order"], 2)
        self.assertEqual(order["pages_with_order_pairs"], 2)
        self.assertEqual(order["pages_with_partial_line_matches"], 1)
        self.assertEqual(order["pages_with_complete_order_evidence"], 1)
        self.assertNotIn("kitav_local", result["rankings"]["reading_order_by_highest_accuracy"])

    def test_all_partial_segmentation_pages_have_no_aggregate_f1(self):
        reports = [
            _report(
                human_verified=True, chars=100,
                tesseract_edits=0, tesseract_units=100,
                line_tp=5, line_fp=2, line_fn=5,
                heocr_line_edits=0, heocr_line_units=100,
            ),
            _report(
                human_verified=True, chars=100,
                tesseract_edits=0, tesseract_units=100,
                line_tp=4, line_fp=3, line_fn=6,
                heocr_line_edits=0, heocr_line_units=100,
            ),
        ]
        for report in reports:
            report["multi_engine_benchmark"]["line_detection_engines"]["kitav_local"]["coverage_complete"] = False

        result = aggregate_reports(reports, ["partial_a", "partial_b"])
        item = result["line_detection_engines"]["kitav_local"]

        self.assertEqual(item["pages_present"], 2)
        self.assertEqual(item["pages_full_coverage"], 0)
        self.assertEqual(item["pages_partial"], 2)
        self.assertIsNone(item["f1"])
        self.assertIsNone(item["precision"])
        self.assertNotIn("kitav_local", result["rankings"]["line_detection_by_highest_f1"])
        page = render_aggregate_html(result)
        self.assertIn("לא זמין", page)
        self.assertIn("חלקיים: 2", page)

    def test_partial_segmentation_pages_remain_visible_but_are_not_aggregated_or_ranked(self):
        reports = [
            _report(
                human_verified=True, chars=100,
                tesseract_edits=0, tesseract_units=100,
                line_tp=10, line_fp=0, line_fn=0,
                heocr_line_edits=0, heocr_line_units=100,
            ),
            _report(
                human_verified=True, chars=100,
                tesseract_edits=0, tesseract_units=100,
                line_tp=1, line_fp=8, line_fn=9,
                heocr_line_edits=0, heocr_line_units=100,
            ),
        ]
        reports[1]["multi_engine_benchmark"]["line_detection_engines"]["kitav_local"]["coverage_complete"] = False

        result = aggregate_reports(reports, ["page_a", "page_b"])
        item = result["line_detection_engines"]["kitav_local"]

        self.assertEqual(item["pages_present"], 2)
        self.assertEqual(item["pages_expected"], 2)
        self.assertEqual(item["pages_full_coverage"], 1)
        self.assertEqual(item["pages_partial"], 1)
        self.assertEqual(item["true_positive"], 10)
        self.assertEqual(item["false_positive"], 0)
        self.assertEqual(item["false_negative"], 0)
        self.assertNotIn("kitav_local", result["rankings"]["line_detection_by_highest_f1"])

        page = render_aggregate_html(result)
        self.assertIn("חלקיים: 1", page)
        self.assertIn("100.00%", page)

    def test_engine_versions_are_separated_in_multi_page_aggregates(self):
        reports = [
            _report(
                human_verified=True, chars=100,
                tesseract_edits=1, tesseract_units=100,
                line_tp=10, line_fp=0, line_fn=0,
                heocr_line_edits=1, heocr_line_units=100,
            ),
            _report(
                human_verified=True, chars=100,
                tesseract_edits=2, tesseract_units=100,
                line_tp=10, line_fp=0, line_fn=0,
                heocr_line_edits=1, heocr_line_units=100,
            ),
        ]
        for report, version in zip(reports, ("5.3.0", "5.4.0")):
            report["multi_engine_benchmark"]["ocr_engines"]["tesseract_page_psm_6"]["engine_metadata"] = {
                "version": version,
            }

        result = aggregate_reports(reports, ["page_a", "page_b"])
        tesseract_groups = [
            (key, value) for key, value in result["ocr_engines"].items()
            if key.startswith("tesseract_page_psm_6@")
        ]

        self.assertEqual(len(tesseract_groups), 2)
        self.assertTrue(all(value["pages_present"] == 1 for _, value in tesseract_groups))
        self.assertNotIn("tesseract_page_psm_6", result["rankings"]["ocr_by_lowest_cer_then_wer"])
        self.assertTrue(all(value["engine_metadata"]["version"] in {"5.3.0", "5.4.0"}
                            for _, value in tesseract_groups))

    def test_missing_page_engine_is_not_ranked_as_full_dataset_result(self):
        reports = [
            _report(
                human_verified=True, chars=100,
                tesseract_edits=0, tesseract_units=100,
                line_tp=10, line_fp=0, line_fn=0,
                heocr_line_edits=0, heocr_line_units=100,
            ),
            _report(
                human_verified=True, chars=100,
                tesseract_edits=0, tesseract_units=100,
                line_tp=10, line_fp=0, line_fn=0,
                heocr_line_edits=0, heocr_line_units=100,
                include_hybrid=False,
            ),
        ]
        result = aggregate_reports(reports)
        self.assertEqual(result["line_detection_engines"]["kitav_local"]["pages_present"], 1)
        self.assertEqual(result["line_detection_engines"]["kitav_local"]["pages_missing"], 1)
        self.assertNotIn("kitav_local", result["rankings"]["line_detection_by_highest_f1"])

    def test_aggregate_dashboard_contains_metrics_but_not_transcripts(self):
        report = _report(
            human_verified=True, chars=50,
            tesseract_edits=1, tesseract_units=50,
            line_tp=5, line_fp=0, line_fn=0,
            heocr_line_edits=1, heocr_line_units=50,
        )
        report["multi_engine_benchmark"]["ocr_engines"]["tesseract_page_psm_6"]["engine_metadata"] = {
            "version": "5.3.0",
            "hebrew_model_sha256": "a" * 64,
        }
        result = aggregate_reports([report], ["<script>alert('x')</script>"])
        page = render_aggregate_html(result)
        self.assertIn("סיכום הערכות KITAV", page)
        self.assertIn("OCR בעמוד שלם", page)
        self.assertIn("חלוקת שורות", page)
        self.assertIn("&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;", page)
        self.assertNotIn("<script>alert", page)
        self.assertNotIn("transcript", page.lower())
        self.assertIn("מדדי CER/WER", page)
        self.assertIn("5.3.0", page)
        self.assertIn("hebrew_model_sha256", page)

        from html.parser import HTMLParser

        class CellValidator(HTMLParser):
            def __init__(self):
                super().__init__()
                self.opened = 0
                self.closed = 0

            def handle_starttag(self, tag, attrs):
                if tag in {"td", "th"}:
                    self.opened += 1

            def handle_endtag(self, tag):
                if tag in {"td", "th"}:
                    self.closed += 1

        validator = CellValidator()
        validator.feed(page)
        self.assertEqual(validator.opened, validator.closed)

    def test_cli_accepts_html_output_path_and_keeps_json_sidecar(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report_path = root / "page.json"
            html_path = root / "aggregate.html"
            json_path = root / "aggregate.json"
            report_path.write_text(
                json.dumps(_report(
                    human_verified=True, chars=20,
                    tesseract_edits=0, tesseract_units=20,
                    line_tp=2, line_fp=0, line_fn=0,
                    heocr_line_edits=0, heocr_line_units=20,
                )),
                encoding="utf-8",
            )

            stdout = StringIO()
            with redirect_stdout(stdout):
                exit_code = aggregate_main([str(report_path), "--output", str(html_path)])

            self.assertEqual(exit_code, 0)
            self.assertIn("<!doctype html>", html_path.read_text(encoding="utf-8"))
            self.assertEqual(
                json.loads(json_path.read_text(encoding="utf-8"))["schema"],
                "kitav.evaluation.aggregate.v1",
            )
            response = json.loads(stdout.getvalue())
            self.assertEqual(response["report"], str(json_path.resolve()))
            self.assertEqual(response["html_report"], str(html_path.resolve()))

    def test_cli_writes_json_and_html_sidecar(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report_path = root / "page.json"
            output_path = root / "aggregate.json"
            report_path.write_text(
                json.dumps(_report(
                    human_verified=True, chars=10,
                    tesseract_edits=0, tesseract_units=10,
                    line_tp=2, line_fp=0, line_fn=0,
                    heocr_line_edits=0, heocr_line_units=10,
                )),
                encoding="utf-8",
            )
            stdout = StringIO()
            with redirect_stdout(stdout):
                exit_code = aggregate_main([str(report_path), "--output", str(output_path)])

            self.assertEqual(exit_code, 0)
            self.assertTrue(output_path.is_file())
            self.assertTrue(output_path.with_suffix(".html").is_file())
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["document_count"], 1)
            response = json.loads(stdout.getvalue())
            self.assertEqual(response["report"], str(output_path.resolve()))
            self.assertEqual(response["html_report"], str(output_path.with_suffix(".html").resolve()))


if __name__ == "__main__":
    unittest.main()
