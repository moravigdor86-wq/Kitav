# -*- coding: utf-8 -*-
"""Verify the pinned HeOCR release, bundled handwriting reader, and isolated runtime.

This is a dependency/API smoke test only. It does not download models or run OCR
on a user's document. CI uses a synthetic HTML file to exercise the public API.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import math
import platform
import sys
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

EXPECTED_VERSION = "0.4.23"
EXPECTED_HANDWRITING_READER_SHA256 = (
    "8edc4ffefb1d0a606717391d635300b27796fd5fdb9bd8c48f81bf3c4606b120"
)
EXPECTED_HANDWRITING_READER_SIZE = 47_218_690
EXPECTED_PAGE_SEGMENTER_SHA256 = (
    "da590ab68fa879aef0c360c2f1427fe94dd7d10379d99123b235c0da037ce1bd"
)
REQUIRED_EXTRACT_PARAMETERS = {
    "ocr",
    "ocr_lang",
    "tesseract",
    "handwriting_lines",
    "handwriting_auto_page",
    "handwriting_auto_line",
    "crnn_word_confidence",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_runtime() -> dict[str, Any]:
    python_version = (sys.version_info.major, sys.version_info.minor)
    if not (3, 11) <= python_version <= (3, 14):
        raise RuntimeError(f"Unsupported Python runtime for this pinned test: {python_version}")

    installed_version = importlib.metadata.version("heocr")
    if installed_version != EXPECTED_VERSION:
        raise RuntimeError(
            f"Expected HeOCR {EXPECTED_VERSION}, found {installed_version}"
        )

    import cv2
    import heocr
    import numpy
    import onnxruntime
    from heocr import models
    from heocr.ocr.handwriting_lines import ALPHABET_SHA256, PRIORS_SHA256
    from heocr.ocr.handwriting_reader import HandwritingLineReader

    if not callable(getattr(heocr, "extract", None)):
        raise RuntimeError("heocr.extract is not callable")

    signature = inspect.signature(heocr.extract)
    available_parameters = set(signature.parameters)
    missing_parameters = sorted(REQUIRED_EXTRACT_PARAMETERS - available_parameters)
    if missing_parameters:
        raise RuntimeError(
            "HeOCR extraction API is missing Kitav-required parameters: "
            + ", ".join(missing_parameters)
        )

    reader_model = models.HANDWRITING_READER
    reader_path = Path(models.locate(reader_model)).resolve()
    reader_actual_hash = sha256_file(reader_path)
    reader_expected_hash = str(reader_model.sha256).lower()
    if reader_expected_hash != EXPECTED_HANDWRITING_READER_SHA256:
        raise RuntimeError("HeOCR bundled handwriting-reader registry SHA changed")
    if reader_actual_hash != EXPECTED_HANDWRITING_READER_SHA256:
        raise RuntimeError("Bundled handwriting-reader file SHA-256 does not match the pinned release")
    if reader_path.stat().st_size != EXPECTED_HANDWRITING_READER_SIZE:
        raise RuntimeError("Bundled handwriting-reader file size does not match the pinned release")

    # Exercise the actual bundled ONNX handwriting reader on invented pixels.
    # This catches missing/incompatible ONNX Runtime, weights, alphabet or
    # decoder resources without requiring Tesseract, a network request, or a
    # user's document. It is a runtime smoke test, not an accuracy benchmark.
    data_dir = models.bundled_dir()
    line_reader = HandwritingLineReader(
        reader_path,
        data_dir / "heocr_lines_handwriting.alphabet.json",
        data_dir / "heocr_lines_handwriting.priors.json.gz",
        model_sha256=EXPECTED_HANDWRITING_READER_SHA256,
        alphabet_sha256=ALPHABET_SHA256,
        priors_sha256=PRIORS_SHA256,
    )
    line_reader.scales = (1.0,)  # one deterministic CPU pass is enough for compatibility testing
    synthetic_line = Image.new("RGB", (640, 104), "white")
    draw = ImageDraw.Draw(synthetic_line)
    for index, x in enumerate(range(24, 600, 64)):
        y = 24 + (index % 3) * 4
        draw.arc((x, y, x + 42, y + 50), 195, 345, fill=(30, 30, 30), width=3)
        draw.line((x + 22, y + 20, x + 57, y + 8), fill=(30, 30, 30), width=3)
    synthetic_text, synthetic_confidence = line_reader.read(synthetic_line)
    if not isinstance(synthetic_text, str):
        raise RuntimeError("Bundled handwriting reader did not return text")
    if (not math.isfinite(float(synthetic_confidence))
            or not 0.0 <= float(synthetic_confidence) <= 1.0):
        raise RuntimeError("Bundled handwriting reader returned an invalid confidence value")

    page_model = models.HANDWRITING_SEGMENTER_ONNX
    page_model_metadata = {
        "sha256": str(page_model.sha256).lower(),
        "size_bytes": int(page_model.size),
        "bundled": bool(page_model.bundled),
    }
    if page_model_metadata["sha256"] != EXPECTED_PAGE_SEGMENTER_SHA256:
        raise RuntimeError("HeOCR page-segmenter registry SHA changed")
    if page_model_metadata["size_bytes"] != 5_078_708:
        raise RuntimeError("HeOCR page-segmenter registry size changed")

    # A tiny local HTML input exercises the public extraction API without
    # Tesseract, handwriting, network access, or any personal document.
    with tempfile.TemporaryDirectory(prefix="kitav-heocr-smoke-") as temporary:
        sample = Path(temporary) / "api-smoke.html"
        sample.write_text(
            "<!doctype html><html lang='he'><meta charset='utf-8'>"
            "<body><main><p>בדיקת ממשק Kitav ו־HeOCR</p></main></body></html>",
            encoding="utf-8",
        )
        document = heocr.extract(
            str(sample),
            ocr=False,
            convert=False,
            document_roles=True,
            docx_fields=True,
            vlm=None,
        )
        text = getattr(document, "text", "")
        if not isinstance(text, str) or "בדיקת ממשק Kitav" not in text:
            raise RuntimeError("HeOCR public API smoke test did not return the synthetic HTML text")

    return {
        "status": "success",
        "heocr_version": installed_version,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "modules": {
            "onnxruntime": getattr(onnxruntime, "__version__", "unknown"),
            "numpy": getattr(numpy, "__version__", "unknown"),
            "opencv": getattr(cv2, "__version__", "unknown"),
        },
        "api": {
            "extract_callable": True,
            "required_parameters_verified": sorted(REQUIRED_EXTRACT_PARAMETERS),
            "synthetic_html_smoke_test": "passed",
        },
        "models": {
            "handwriting_line_reader": {
                "status": "verified",
                "sha256": reader_actual_hash,
                "size_bytes": reader_path.stat().st_size,
                "version": "v1.2",
                "bundled": True,
                "synthetic_line_inference": "passed",
            },
            "page_segmenter_onnx": {
                "status": "registry_verified_not_downloaded_by_this_test",
                **page_model_metadata,
            },
        },
        "scope_note": (
            "Package/API/runtime compatibility only. No handwriting accuracy or real-document "
            "OCR quality is measured by this smoke test."
        ),
    }


def main() -> int:
    report = verify_runtime()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
