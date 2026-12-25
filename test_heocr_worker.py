# -*- coding: utf-8 -*-
"""Offline API-contract tests using a deliberately tiny fake HeOCR object."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("kitav_heocr_worker", ROOT / "engines" / "heocr_worker.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class FakeDoc:
    def __init__(self, text: str):
        self.text = text
        self.unread = []

    def to_json(self):
        return {"document": {"blocks": [{
            "tool": "mock-line-reader", "route": "handwriting-line", "confidence": 0.91
        }]}}

    def to_alto(self, source):
        return '<alto><Layout/></alto>'


class FakeHeOCR:
    def __init__(self):
        self.calls = []

    def extract(self, path, **kwargs):
        self.calls.append({"path": str(path), "kwargs": dict(kwargs)})
        return FakeDoc("טקסט בדיקה")


class FakeModel:
    def __init__(self, name, sha):
        self.name = name
        self.sha256 = sha
        self.public_id = name


class FakeHeOCRModels:
    HANDWRITING_READER = FakeModel("reader", "a" * 64)
    HANDWRITING_SEGMENTER_ONNX = FakeModel("segmenter", "b" * 64)

    @staticmethod
    def locate(model):
        if model.name == "segmenter":
            raise FileNotFoundError("test segmenter not installed")
        return Path(__file__).resolve()

    @staticmethod
    def sha256_of(path):
        import hashlib
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class HeOCRWorkerTests(unittest.TestCase):
    def test_missing_tsv_config_gets_a_local_overlay_without_touching_installation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tessdata = root / "tessdata"
            tessdata.mkdir()
            (tessdata / "heb.traineddata").write_bytes(b"synthetic-hebrew-model")
            overlay_root = root / "kitav" / "models" / "tesseract-tsv-overlay"

            def fake_run(command, **kwargs):
                if command[-1] == "--list-langs":
                    return SimpleNamespace(
                        returncode=0,
                        stdout=f'List of available languages in "{tessdata}" (1):\nheb\n',
                        stderr="",
                    )
                output_base = Path(command[2])
                output_base.with_suffix(".tsv").write_text(
                    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n",
                    encoding="utf-8",
                )
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(MODULE.subprocess, "run", side_effect=fake_run):
                report = MODULE.prepare_tesseract_tsv_support("fake-tesseract", overlay_root)

            self.assertEqual(report["status"], "ready_overlay")
            overlay = Path(report["overlay_dir"])
            self.assertTrue((overlay / "heb.traineddata").is_file())
            self.assertTrue((overlay / "configs" / "tsv").is_file())
            self.assertIn(
                "tessedit_create_tsv",
                (overlay / "configs" / "tsv").read_text(encoding="ascii"),
            )
            self.assertFalse((tessdata / "configs").exists())

    def test_native_tsv_config_is_probed_before_it_is_trusted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tessdata = root / "tessdata"
            (tessdata / "configs").mkdir(parents=True)
            (tessdata / "configs" / "tsv").write_text("tessedit_create_tsv 1\n", encoding="ascii")
            (tessdata / "heb.traineddata").write_bytes(b"synthetic-hebrew-model")
            overlay_root = root / "kitav" / "models" / "tesseract-tsv-overlay"
            commands = []

            def fake_run(command, **kwargs):
                commands.append(list(command))
                if command[-1] == "--list-langs":
                    return SimpleNamespace(
                        returncode=0,
                        stdout=f'List of available languages in "{tessdata}" (1):\nheb\n',
                        stderr="",
                    )
                output_base = Path(command[2])
                output_base.with_suffix(".tsv").write_text(
                    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n",
                    encoding="utf-8",
                )
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(MODULE.subprocess, "run", side_effect=fake_run):
                report = MODULE.prepare_tesseract_tsv_support("fake-tesseract", overlay_root)

            self.assertEqual(report["status"], "ready_native")
            self.assertEqual(report["mode"], "native")
            self.assertEqual(report["probe_language"], "heb")
            probed_tessdata = Path(commands[-1][commands[-1].index("--tessdata-dir") + 1]).resolve()
            self.assertEqual(probed_tessdata, tessdata.resolve())
            self.assertFalse(overlay_root.exists())

    def test_native_tsv_config_is_rejected_when_runtime_probe_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tessdata = root / "tessdata"
            (tessdata / "configs").mkdir(parents=True)
            (tessdata / "configs" / "tsv").write_text("tessedit_create_tsv 1\n", encoding="ascii")
            (tessdata / "heb.traineddata").write_bytes(b"synthetic-hebrew-model")

            def fake_run(command, **kwargs):
                if command[-1] == "--list-langs":
                    return SimpleNamespace(
                        returncode=0,
                        stdout=f'List of available languages in "{tessdata}" (1):\nheb\n',
                        stderr="",
                    )
                return SimpleNamespace(returncode=1, stdout="", stderr="TSV output unavailable")

            with patch.object(MODULE.subprocess, "run", side_effect=fake_run):
                report = MODULE.prepare_tesseract_tsv_support(
                    "fake-tesseract", root / "kitav" / "models" / "overlay"
                )

            self.assertEqual(report["status"], "native_probe_failed")
            self.assertIn("TSV output unavailable", report["detail"])

    def test_overlay_refreshes_same_size_same_timestamp_model_when_hash_changes(self):
        import os

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tessdata = root / "tessdata"
            tessdata.mkdir()
            source_model = tessdata / "heb.traineddata"
            source_model.write_bytes(b"model-one")
            overlay_root = root / "kitav" / "models" / "tesseract-tsv-overlay"

            def fake_run(command, **kwargs):
                if command[-1] == "--list-langs":
                    return SimpleNamespace(
                        returncode=0,
                        stdout=f'List of available languages in "{tessdata}" (1):\nheb\n',
                        stderr="",
                    )
                output_base = Path(command[2])
                output_base.with_suffix(".tsv").write_text(
                    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n",
                    encoding="utf-8",
                )
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(MODULE.subprocess, "run", side_effect=fake_run):
                first = MODULE.prepare_tesseract_tsv_support("fake-tesseract", overlay_root)
                self.assertEqual(first["status"], "ready_overlay")
                copied_model = Path(first["overlay_dir"]) / "heb.traineddata"
                self.assertEqual(copied_model.read_bytes(), b"model-one")

                source_model.write_bytes(b"model-two")
                old_stat = copied_model.stat()
                os.utime(source_model, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
                second = MODULE.prepare_tesseract_tsv_support("fake-tesseract", overlay_root)

            self.assertEqual(second["status"], "ready_overlay")
            self.assertEqual(copied_model.read_bytes(), b"model-two")

    def test_whole_page_and_all_line_crops_are_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "page.png"
            Image.new("RGB", (502, 768), "white").save(image)
            # Add simple Hebrew-like ink lines so the actual local segmenter has input.
            from PIL import ImageDraw
            with Image.open(image) as im:
                draw = ImageDraw.Draw(im)
                for y in range(80, 700, 27):
                    draw.line((30, y, 470, y + 2), fill=(20, 30, 130), width=3)
                im.save(image)
            out = root / "out"
            fake = FakeHeOCR()
            result = MODULE.run_heocr(image, out, ROOT / "kitav_engine", heocr_module=fake,
                                      heocr_models_module=FakeHeOCRModels)
            self.assertEqual(result["status"], "success")
            self.assertGreaterEqual(result["run_duration_seconds"], 0)
            self.assertGreaterEqual(result["whole_page_runtime_seconds"], 0)
            self.assertGreaterEqual(result["segmentation_runtime_seconds"], 0)
            self.assertGreaterEqual(result["line_ocr_total_runtime_seconds"], 0)
            self.assertEqual(result["confidence_metadata_count"], result["line_count_supplied"] + 1)
            self.assertEqual(result["whole_page"]["confidence_hints"][0]["value"], "0.91")
            self.assertTrue(all("runtime_seconds" in row for row in result["line_reads"]))
            self.assertGreater(result["line_count_supplied"], 0)
            self.assertEqual(result["line_count_detected"], result["line_count_supplied"])
            self.assertTrue(result["line_evaluation_complete"])
            self.assertEqual(result["line_read_success_count"], result["line_count_supplied"])
            self.assertEqual(len(fake.calls), 1 + result["line_count_supplied"])
            self.assertTrue(result["model_inventory"]["line_reader_ready"])
            self.assertFalse(result["model_inventory"]["page_reader_ready"])
            self.assertFalse(fake.calls[0]["kwargs"]["handwriting_auto_page"])
            self.assertTrue(fake.calls[1]["kwargs"]["handwriting_auto_line"])
            self.assertFalse(fake.calls[1]["kwargs"]["crnn_word_confidence"])
            self.assertEqual(fake.calls[1]["kwargs"]["ocr_lang"], "heb")
            self.assertTrue((out / "whole_page.json").is_file())
            self.assertTrue((out / "whole_page.alto.xml").is_file())
            self.assertTrue((out / "line_reads.json").is_file())
            self.assertTrue((out / "line_text.txt").is_file())
            self.assertEqual(len(list((out / "lines").glob("line_*.png"))), result["line_count_supplied"])

    def test_failed_heocr_line_read_keeps_its_position_in_joined_text(self):
        class FailFirstLine(FakeHeOCR):
            def extract(self, path, **kwargs):
                self.calls.append({"path": str(path), "kwargs": dict(kwargs)})
                # First call is whole-page OCR; second call is the first line crop.
                if len(self.calls) == 2:
                    raise RuntimeError("synthetic line OCR failure")
                return FakeDoc("טקסט בדיקה")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "page.png"
            Image.new("RGB", (502, 768), "white").save(image)
            from PIL import ImageDraw
            with Image.open(image) as im:
                draw = ImageDraw.Draw(im)
                for y in range(80, 700, 27):
                    draw.line((30, y, 470, y + 2), fill=(20, 30, 130), width=3)
                im.save(image)

            fake = FailFirstLine()
            result = MODULE.run_heocr(
                image, root / "out", ROOT / "kitav_engine",
                heocr_module=fake, heocr_models_module=FakeHeOCRModels,
            )

            self.assertTrue(result["line_evaluation_complete"])
            self.assertEqual(result["line_reads"][0]["status"], "error")
            self.assertGreaterEqual(result["line_reads"][0]["runtime_seconds"], 0)
            self.assertEqual(
                result["text_from_line_crops"].splitlines()[0],
                "",
            )
            self.assertEqual(
                len(result["text_from_line_crops"].splitlines()),
                result["line_count_supplied"],
            )

    def test_failed_r4d_line_read_keeps_its_position_in_joined_text(self):
        class FailFirstR4DLine(FakeHeOCR):
            def extract(self, path, **kwargs):
                self.calls.append({"path": str(path), "kwargs": dict(kwargs)})
                if "/r4d_lines/line_001.png" in str(path).replace("\\", "/"):
                    raise RuntimeError("synthetic R4D line OCR failure")
                return FakeDoc("טקסט בדיקה")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "page.png"
            Image.new("RGB", (140, 100), "white").save(image)
            from PIL import ImageDraw
            with Image.open(image) as im:
                draw = ImageDraw.Draw(im)
                draw.line((8, 22, 130, 22), fill=(20, 20, 120), width=3)
                draw.line((8, 72, 130, 72), fill=(20, 20, 120), width=3)
                im.save(image)
            geom = root / "geometry.json"
            geom.write_text(json.dumps({
                "lines": [
                    {"order": 0, "polygon": [[5, 5], [135, 5], [135, 40], [5, 40]]},
                    {"order": 1, "polygon": [[5, 50], [135, 50], [135, 90], [5, 90]]},
                ],
            }), encoding="utf-8")

            result = MODULE.run_heocr(
                image, root / "out", ROOT / "kitav_engine",
                heocr_module=FailFirstR4DLine(),
                r4d_geometry_path=geom,
                heocr_models_module=FakeHeOCRModels,
            )

            self.assertEqual(result["r4d_line_reads"][0]["status"], "error")
            self.assertEqual(result["r4d_line_reads"][1]["status"], "success")
            r4d_text = (root / "out" / "r4d_line_text.txt").read_text(encoding="utf-8")
            self.assertEqual(r4d_text.splitlines(), ["", "טקסט בדיקה"])

    def test_max_lines_limit_is_respected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "page.png"
            Image.new("RGB", (502, 768), "white").save(image)
            from PIL import ImageDraw
            with Image.open(image) as im:
                draw = ImageDraw.Draw(im)
                for y in range(80, 700, 25):
                    draw.line((25, y, 475, y), fill=(10, 20, 130), width=3)
                im.save(image)
            fake = FakeHeOCR()
            result = MODULE.run_heocr(image, root / "out", ROOT / "kitav_engine", max_lines=3,
                                      heocr_module=fake, heocr_models_module=FakeHeOCRModels)
            self.assertLessEqual(result["line_count_supplied"], 3)
            self.assertGreaterEqual(result["line_count_detected"], result["line_count_supplied"])
            self.assertGreater(result["line_count_detected"], result["line_count_supplied"])
            self.assertEqual(result["line_crop_limit"], 3)
            self.assertFalse(result["line_evaluation_complete"])
            self.assertEqual(len(fake.calls), 1 + result["line_count_supplied"])
            self.assertTrue(all(call["kwargs"].get("handwriting_auto_line") is True for call in fake.calls[1:]))

    def test_r4d_geometry_is_used_for_separate_line_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "page.png"
            Image.new("RGB", (120, 80), "white").save(image)
            from PIL import ImageDraw
            with Image.open(image) as im:
                draw = ImageDraw.Draw(im)
                draw.line((8, 25, 110, 25), fill=(20, 20, 120), width=3)
                im.save(image)
            geom = root / "geometry.json"
            geom.write_text(json.dumps({"lines": [{"order": 0, "polygon": [[5, 10], [115, 10], [115, 40], [5, 40]]}]}), encoding="utf-8")
            fake = FakeHeOCR()
            result = MODULE.run_heocr(image, root / "out", ROOT / "kitav_engine",
                                      heocr_module=fake, r4d_geometry_path=geom, heocr_models_module=FakeHeOCRModels)
            self.assertEqual(result["r4d_line_count_supplied"], 1)
            self.assertEqual(result["r4d_line_read_success_count"], 1)
            self.assertTrue((root / "out" / "r4d_lines" / "line_001.png").is_file())
            self.assertEqual(len(fake.calls), 1 + result["line_count_supplied"] + 1)
            self.assertTrue(fake.calls[-1]["kwargs"]["handwriting_auto_line"])

    def test_page_route_is_enabled_only_when_verified_model_and_onnx_are_present(self):
        class ReadyModels(FakeHeOCRModels):
            @staticmethod
            def locate(model):
                return Path(__file__).resolve()

        inventory = MODULE.inspect_heocr_models(ReadyModels)
        self.assertTrue(inventory["line_reader_ready"])
        # This sandbox intentionally has no ONNX Runtime, so a page model file
        # by itself cannot enable the page route.
        self.assertFalse(inventory["page_reader_ready"])



if __name__ == "__main__":
    unittest.main()
