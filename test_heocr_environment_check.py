from __future__ import annotations
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("heocr_environment_check", ROOT / "engines" / "heocr_environment_check.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def base_report(version="0.4.23"):
    return {
        "heocr_version": version,
        "heocr_extract_api": True,
        "modules": {
            "heocr": {"status": "available"},
            "onnxruntime": {"status": "available"},
            "opencv": {"status": "available"},
        },
        "models": {
            "handwriting_line_reader": {"status": "verified"},
            "page_segmenter_onnx": {"status": "verified"},
        },
        "tesseract": {"status": "ready"},
    }


class HeOCREnvironmentCheckTests(unittest.TestCase):
    def test_verified_0422_with_models_enables_all_routes(self):
        caps = MODULE.derive_capabilities(base_report())
        self.assertTrue(caps["handwriting_line_reader_ready"])
        self.assertTrue(caps["whole_page_handwriting_route_ready"])
        self.assertTrue(caps["kitav_line_crops_ready"])
        self.assertEqual(caps["recommended_install_status"], "ready")

    def test_old_or_newer_unpinned_package_is_not_accepted(self):
        for version in ("0.4.21", "0.4.23", "unknown"):
            with self.subTest(version=version):
                caps = MODULE.derive_capabilities(base_report(version))
                self.assertFalse(caps["handwriting_line_reader_ready"])
                self.assertFalse(caps["whole_page_handwriting_route_ready"])
                self.assertEqual(caps["recommended_install_status"], "incomplete")

    def test_optional_page_model_missing_keeps_line_reader_ready(self):
        report = base_report()
        report["models"]["page_segmenter_onnx"] = {"status": "missing_or_invalid"}
        caps = MODULE.derive_capabilities(report)
        self.assertTrue(caps["handwriting_line_reader_ready"])
        self.assertTrue(caps["kitav_line_crops_ready"])
        self.assertFalse(caps["whole_page_handwriting_route_ready"])

    def test_tesseract_only_does_not_claim_heocr_ready(self):
        report = {"modules": {"heocr": {"status": "missing"}}, "models": {},
                  "tesseract": {"status": "ready"}}
        caps = MODULE.derive_capabilities(report)
        self.assertTrue(caps["whole_page_hebrew_ocr_ready"])
        self.assertFalse(caps["handwriting_line_reader_ready"])
        self.assertEqual(caps["recommended_install_status"], "incomplete")


if __name__ == "__main__":
    unittest.main()


def test_python_314_is_supported_but_310_is_not():
    from engines.heocr_environment_check import is_supported_python_version
    assert is_supported_python_version((3, 14))
    assert is_supported_python_version((3, 13))
    assert not is_supported_python_version((3, 10))
    assert not is_supported_python_version((3, 15))


def test_old_heocr_release_is_rejected():
    from engines.heocr_environment_check import derive_capabilities
    report = base_report(version="0.4.22")
    result = derive_capabilities(report)
    assert result["heocr_version_supported"] is False
    assert result["handwriting_line_reader_ready"] is False
