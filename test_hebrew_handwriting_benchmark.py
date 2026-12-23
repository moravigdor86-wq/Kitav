from __future__ import annotations

import io
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image, ImageDraw

from kitav_engine.evaluation.run_hebrew_handwriting_benchmark import (
    configure_fast_reader, evaluate_rows, load_reader, main, reader_run_settings,
    word_coverage, write_html_report,
)


class FakeReader:
    scales = (0.8, 1.0, 1.2)

    def read(self, image):
        marker = image.getpixel((0, 0))[0]
        if marker == 30:
            return "שלום", 0.91
        if marker == 60:
            return "", 0.0
        if marker == 90:
            raise RuntimeError("synthetic reader failure")
        return "שלם", 0.75


class HebrewHandwritingBenchmarkTests(unittest.TestCase):
    def test_word_coverage_uses_multiset_and_preserves_repeated_tokens(self):
        result = word_coverage("שלום בית בית", "בית שלום")
        self.assertEqual(result["matched_tokens"], 2)
        self.assertEqual(result["reference_tokens"], 3)
        self.assertAlmostEqual(result["rate"], 2 / 3)

    def test_line_config_reports_all_samples_and_never_stores_transcripts(self):
        rows = [
            {"image": Image.new("RGB", (80, 24), (30, 30, 30)), "text": "שלום"},
            {"image": Image.new("RGB", (80, 24), (60, 60, 60)), "text": "בית"},
            {"image": Image.new("RGB", (80, 24), (90, 90, 90)), "text": "ספר"},
        ]
        result = evaluate_rows(rows, FakeReader(), config="lines")

        self.assertEqual(result["lines_evaluated"], 3)
        self.assertEqual(result["successful_reads"], 1)
        self.assertEqual(result["blank_outputs"], 1)
        self.assertEqual(result["read_errors"], 1)
        self.assertEqual(
            result["metrics_including_blank_and_failed_reads"]["sample_count"], 3
        )
        self.assertEqual(
            result["metrics_excluding_blank_and_failed_reads"]["sample_count"], 1
        )
        serialized = str(result)
        self.assertNotIn("שלום", serialized)
        self.assertNotIn("בית", serialized)
        self.assertNotIn("ספר", serialized)
        self.assertNotIn("writer_gender", serialized)
        self.assertNotIn("user_id", serialized)

        with TemporaryDirectory() as temporary:
            html_path = Path(temporary) / "report.html"
            write_html_report(result, html_path)
            html_report = html_path.read_text(encoding="utf-8")
            self.assertIn("CER מיקרו", html_report)
            self.assertIn("כיסוי מילים מיקרו", html_report)
            self.assertIn("פלט ריק", html_report)
            self.assertNotIn("שלום", html_report)
            self.assertNotIn("writer_gender", html_report)

    def test_pages_config_crops_each_gold_line_in_page_coordinates(self):
        page = Image.new("RGB", (100, 60), "white")
        draw = ImageDraw.Draw(page)
        draw.rectangle((5, 5, 44, 25), fill=(30, 30, 30))
        draw.rectangle((50, 5, 94, 25), fill=(60, 60, 60))
        rows = [{
            "image": page,
            "lines": [
                {"text": "שלום", "bbox": {"x": 5, "y": 5, "w": 40, "h": 21}},
                {"text": "בית", "bbox": {"x": 50, "y": 5, "w": 45, "h": 21}},
            ],
        }]

        result = evaluate_rows(rows, FakeReader(), config="pages")

        self.assertEqual(result["lines_evaluated"], 2)
        self.assertEqual(result["successful_reads"], 1)
        self.assertEqual(result["blank_outputs"], 1)
        self.assertFalse(result["segmentation_evaluated"])

    def test_max_sample_limit_stops_without_reading_extra_lines(self):
        rows = [
            {"image": Image.new("RGB", (30, 15), (30, 30, 30)), "text": "שלום"}
            for _ in range(5)
        ]
        result = evaluate_rows(rows, FakeReader(), config="lines", max_samples=2)
        self.assertEqual(result["lines_evaluated"], 2)
        self.assertEqual(result["reference_lines_seen"], 2)

    def test_invalid_bbox_is_counted_and_later_lines_continue(self):
        rows = [{
            "image": Image.new("RGB", (50, 20), "white"),
            "lines": [
                {"text": "שלום", "bbox": {"x": 1, "y": 1, "w": 0, "h": 3}},
                {"text": "בית", "bbox": {"x": 5, "y": 5, "w": 20, "h": 10}},
            ],
        }]
        result = evaluate_rows(rows, FakeReader(), config="pages")
        self.assertEqual(result["lines_evaluated"], 2)
        self.assertEqual(result["crop_or_dataset_errors"], 1)
        self.assertEqual(result["per_sample"][0]["status"], "error")
        self.assertEqual(result["per_sample"][1]["status"], "success")


    def test_cli_opens_the_custom_report_path_only_after_success(self):
        rows = [{"image": Image.new("RGB", (40, 18), (30, 30, 30)), "text": "שלום"}]
        model_info = {
            "package": "HeOCR", "version": "0.4.23",
            "model": "synthetic-test-reader", "sha256": "a" * 64,
            "inference_provider": "CPUExecutionProvider",
        }
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "custom" / "benchmark.json"
            html_path = output.with_suffix(".html")
            with patch(
                "kitav_engine.evaluation.run_hebrew_handwriting_benchmark.load_huggingface_dataset",
                return_value=rows,
            ), patch(
                "kitav_engine.evaluation.run_hebrew_handwriting_benchmark.load_reader",
                return_value=(FakeReader(), model_info),
            ), patch("webbrowser.open") as open_browser, redirect_stdout(io.StringIO()):
                exit_code = main(["--config", "lines", "--output", str(output), "--open-report"])
            self.assertEqual(exit_code, 0)
            self.assertTrue(output.is_file())
            self.assertTrue(html_path.is_file())
            open_browser.assert_called_once_with(html_path.resolve().as_uri())

    def test_cli_does_not_open_report_after_a_crop_failure(self):
        rows = [{
            "image": Image.new("RGB", (30, 20), "white"),
            "lines": [{"text": "שלום", "bbox": {"x": 1, "y": 1, "w": 0, "h": 4}}],
        }]
        model_info = {
            "package": "HeOCR", "version": "0.4.23",
            "model": "synthetic-test-reader", "sha256": "b" * 64,
            "inference_provider": "CPUExecutionProvider",
        }
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "benchmark.json"
            with patch(
                "kitav_engine.evaluation.run_hebrew_handwriting_benchmark.load_huggingface_dataset",
                return_value=rows,
            ), patch(
                "kitav_engine.evaluation.run_hebrew_handwriting_benchmark.load_reader",
                return_value=(FakeReader(), model_info),
            ), patch("webbrowser.open") as open_browser, redirect_stdout(io.StringIO()):
                exit_code = main(["--config", "pages", "--output", str(output), "--open-report"])
            self.assertEqual(exit_code, 1)
            self.assertTrue(output.is_file())
            open_browser.assert_not_called()


    def test_nc_loader_is_explicit_and_records_licence_and_all_pins(self):
        class FakeNCRuntime:
            def __init__(self):
                self.tta = 3

        class FakeNCReader:
            licence = "CC-BY-NC-SA-4.0"

            def __init__(self):
                self.reader = FakeNCRuntime()

            def read(self, image):
                return "שלום", 0.9

        fake_reader = FakeNCReader()
        pins = {
            "backbone.fp16.onnx": "sha256:" + "a" * 64,
            "head.bin": "sha256:" + "b" * 64,
            "charlm.bin": "sha256:" + "c" * 64,
            "words.bin": "sha256:" + "d" * 64,
            "charset.json": "sha256:" + "e" * 64,
        }
        fake_heocr = types.ModuleType("heocr")
        fake_heocr.__path__ = []
        fake_ocr = types.ModuleType("heocr.ocr")
        fake_ocr.__path__ = []
        fake_nc = types.ModuleType("heocr.ocr.handwriting_nc")
        fake_nc.load = lambda: (fake_reader, "heocr-reader-handwriting-nc v1.2", pins)
        fake_nc.primary_pin = lambda values: values["backbone.fp16.onnx"]

        with patch(
            "kitav_engine.evaluation.run_hebrew_handwriting_benchmark.importlib.metadata.version",
            return_value="0.4.23",
        ), patch.dict(sys.modules, {
            "heocr": fake_heocr,
            "heocr.ocr": fake_ocr,
            "heocr.ocr.handwriting_nc": fake_nc,
        }):
            reader, info = load_reader("nc")

        self.assertIs(reader, fake_reader)
        self.assertEqual(info["reader_kind"], "nc")
        self.assertEqual(info["licence"], "CC-BY-NC-SA-4.0")
        self.assertEqual(info["model"], "heocr-reader-handwriting-nc v1.2")
        self.assertEqual(info["sha256"], "a" * 64)
        self.assertEqual(info["files_sha256"]["head.bin"], "b" * 64)
        self.assertEqual(fake_reader.reader.tta, 3)

    def test_fast_mode_changes_only_the_selected_reader_scale_count(self):
        class FakeNCRuntime:
            tta = 3

        class FakeNCReader:
            reader = FakeNCRuntime()

        nc_reader = FakeNCReader()
        configure_fast_reader(nc_reader, "nc")
        self.assertEqual(nc_reader.reader.tta, 1)

        apache_reader = FakeReader()
        configure_fast_reader(apache_reader, "apache")
        self.assertEqual(apache_reader.scales, (1.0,))
        self.assertEqual(reader_run_settings(nc_reader, "nc"), {
            "reader_scales": None, "reader_tta_views": 1,
        })
        self.assertEqual(reader_run_settings(apache_reader, "apache"), {
            "reader_scales": [1.0], "reader_tta_views": 1,
        })

    def test_cli_records_the_selected_noncommercial_reader(self):
        rows = [{"image": Image.new("RGB", (40, 18), (30, 30, 30)), "text": "שלום"}]

        class FakeNCRuntime:
            tta = 3

        class FakeNCReader:
            def __init__(self):
                self.reader = FakeNCRuntime()

            def read(self, image):
                return "שלום", 0.9

        nc_reader = FakeNCReader()
        model_info = {
            "package": "HeOCR",
            "version": "0.4.23",
            "model": "heocr-reader-handwriting-nc v1.2",
            "reader_kind": "nc",
            "licence": "CC-BY-NC-SA-4.0",
            "sha256": "a" * 64,
            "inference_provider": "CPUExecutionProvider",
        }
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "nc" / "result.json"
            html_path = output.with_suffix(".html")
            with patch(
                "kitav_engine.evaluation.run_hebrew_handwriting_benchmark.load_huggingface_dataset",
                return_value=rows,
            ), patch(
                "kitav_engine.evaluation.run_hebrew_handwriting_benchmark.load_reader",
                return_value=(nc_reader, model_info),
            ) as load_selected, redirect_stdout(io.StringIO()):
                exit_code = main([
                    "--reader", "nc", "--fast", "--config", "lines",
                    "--output", str(output),
                ])

            self.assertEqual(exit_code, 0)
            load_selected.assert_called_once_with("nc")
            self.assertEqual(nc_reader.reader.tta, 1)
            report = __import__("json").loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["run_options"]["reader"], "nc")
            self.assertEqual(report["run_options"]["reader_tta_views"], 1)
            self.assertIsNone(report["run_options"]["reader_scales"])
            self.assertEqual(report["model"]["licence"], "CC-BY-NC-SA-4.0")
            self.assertIn("CC-BY-NC-SA-4.0", html_path.read_text(encoding="utf-8"))



    def test_both_mode_uses_identical_samples_and_writes_a_private_side_by_side_report(self):
        rows = [
            {"image": Image.new("RGB", (40, 18), (30, 30, 30)), "text": "שלום"},
            {"image": Image.new("RGB", (40, 18), (60, 60, 60)), "text": "בית"},
        ]

        class FakeNCRuntime:
            def __init__(self):
                self.tta = 3

        class FakeNCReader:
            licence = "CC-BY-NC-SA-4.0"

            def __init__(self):
                self.reader = FakeNCRuntime()

            def read(self, image):
                marker = image.getpixel((0, 0))[0]
                if marker == 30:
                    return "שלום", 0.94
                if marker == 60:
                    return "בית", 0.92
                return "", 0.0

        apache_info = {
            "package": "HeOCR", "version": "0.4.23",
            "model": "heocr-reader-handwriting v1.2",
            "reader_kind": "apache", "licence": "Apache-2.0",
            "sha256": "a" * 64, "inference_provider": "CPUExecutionProvider",
        }
        nc_info = {
            "package": "HeOCR", "version": "0.4.23",
            "model": "heocr-reader-handwriting-nc v1.2",
            "reader_kind": "nc", "licence": "CC-BY-NC-SA-4.0",
            "sha256": "b" * 64, "inference_provider": "CPUExecutionProvider",
        }
        nc_reader = FakeNCReader()

        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "paired" / "comparison.json"
            html_path = output.with_suffix(".html")
            with patch(
                "kitav_engine.evaluation.run_hebrew_handwriting_benchmark.load_huggingface_dataset",
                return_value=rows,
            ) as load_data, patch(
                "kitav_engine.evaluation.run_hebrew_handwriting_benchmark.load_reader",
                side_effect=[(FakeReader(), apache_info), (nc_reader, nc_info)],
            ) as load_model, redirect_stdout(io.StringIO()):
                exit_code = main([
                    "--reader", "both", "--fast", "--config", "lines",
                    "--output", str(output),
                ])

            self.assertEqual(exit_code, 0)
            load_data.assert_called_once()
            self.assertEqual(
                [call.args[0] for call in load_model.call_args_list],
                ["apache", "nc"],
            )
            self.assertEqual(nc_reader.reader.tta, 1)
            report = __import__("json").loads(output.read_text(encoding="utf-8"))
            self.assertTrue(report["comparison"]["same_samples_verified"])
            self.assertEqual(report["comparison"]["sample_count"], 2)
            self.assertEqual(report["comparison"]["cer_per_sample"]["nc_better"], 1)
            self.assertEqual(report["comparison"]["cer_per_sample"]["tie"], 1)
            self.assertEqual(report["readers"]["apache"]["lines_evaluated"], 2)
            self.assertEqual(report["readers"]["nc"]["lines_evaluated"], 2)
            self.assertEqual(report["run_options"]["reader"], "both")
            serialized = output.read_text(encoding="utf-8")
            self.assertNotIn('"שלום"', serialized)
            self.assertNotIn('"בית"', serialized)
            html_report = html_path.read_text(encoding="utf-8")
            self.assertIn("CC-BY-NC-SA-4.0", html_report)
            self.assertIn("CER מיקרו", html_report)
            self.assertNotIn("שלום", html_report)
            self.assertNotIn("בית", html_report)

if __name__ == "__main__":
    unittest.main()
