# -*- coding: utf-8 -*-
"""Read-only health check for the isolated HeOCR environment.

The probe never downloads models. Released models are located through HeOCR's
registry, which checks the expected SHA-256 before returning a path.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def module_status(name: str, distribution: str | None = None) -> dict[str, Any]:
    try:
        spec = importlib.util.find_spec(name)
        if spec is None:
            return {"status": "missing"}
        dist = distribution or name.replace("_", "-")
        try:
            version = importlib.metadata.version(dist)
        except Exception:
            version = "unknown"
        return {"status": "available", "version": version}
    except Exception as exc:
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}


def model_status(models: Any, attr: str) -> dict[str, Any]:
    try:
        model = getattr(models, attr)
        path = Path(models.locate(model)).resolve()
        return {"status": "verified", "path": str(path), "size_bytes": path.stat().st_size,
                "sha256": models.sha256_of(path), "expected_sha256": model.sha256,
                "public_id": getattr(model, "public_id", model.name)}
    except Exception as exc:
        return {"status": "missing_or_invalid", "reason": f"{type(exc).__name__}: {exc}"}


def tesseract_status(explicit_path: str | None) -> dict[str, Any]:
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    if os.environ.get("HEOCR_TESSERACT"):
        candidates.append(os.environ["HEOCR_TESSERACT"])
    found = shutil.which("tesseract")
    if found:
        candidates.append(found)
    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            version = subprocess.run([candidate, "--version"], capture_output=True, text=True,
                                     encoding="utf-8", errors="replace", timeout=15)
            langs = subprocess.run([candidate, "--list-langs"], capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=20)
            combined = (langs.stdout or "") + "\n" + (langs.stderr or "")
            names = [line.strip().lower() for line in combined.splitlines()]
            heb = "heb" in names or "hebrew" in names
            eng = "eng" in names or "english" in names
            if version.returncode == 0:
                return {"status": "ready" if heb else "missing_hebrew_language",
                        "path": str(Path(candidate).resolve()),
                        "version": (version.stdout or version.stderr).splitlines()[0],
                        "heb": heb, "eng": eng, "languages_output": combined[-2000:]}
        except Exception:
            continue
    return {"status": "not_found", "heb": False, "eng": False}


SUPPORTED_HEOCR_VERSION = "0.4.23"
MIN_SUPPORTED_PYTHON = (3, 11)
MAX_SUPPORTED_PYTHON = (3, 14)


def is_supported_python_version(version: tuple[int, int]) -> bool:
    return MIN_SUPPORTED_PYTHON <= version <= MAX_SUPPORTED_PYTHON


def derive_capabilities(report: dict[str, Any]) -> dict[str, bool | str]:
    """Derive capabilities conservatively from verified local components."""
    heocr_version_ok = report.get("heocr_version") == SUPPORTED_HEOCR_VERSION
    heocr_api_ready = bool(report.get("heocr_extract_api"))
    modules = report.get("modules", {})
    models = report.get("models", {})
    line_reader_ready = (
        modules.get("heocr", {}).get("status") == "available"
        and heocr_version_ok
        and heocr_api_ready
        and models.get("handwriting_line_reader", {}).get("status") == "verified"
    )
    onnx_ready = modules.get("onnxruntime", {}).get("status") == "available"
    page_segmenter_ready = models.get("page_segmenter_onnx", {}).get("status") == "verified"
    opencv_ready = modules.get("opencv", {}).get("status") == "available"
    tesseract_ready = report.get("tesseract", {}).get("status") == "ready"
    return {
        "heocr_version_supported": bool(heocr_version_ok),
        "heocr_extract_api_ready": bool(heocr_api_ready),
        "handwriting_line_reader_ready": bool(line_reader_ready),
        "whole_page_handwriting_route_ready": bool(line_reader_ready and onnx_ready and page_segmenter_ready),
        "kitav_line_crops_ready": bool(line_reader_ready and opencv_ready),
        "whole_page_hebrew_ocr_ready": bool(tesseract_ready),
        "recommended_install_status": "ready" if line_reader_ready and opencv_ready else "incomplete",
    }


def build_report(root: Path, explicit_tesseract: str | None = None) -> dict[str, Any]:
    root = root.resolve()
    cache = root / "models" / "heocr-cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["HEOCR_MODELS"] = str(cache)
    os.environ["HEOCR_NO_UPDATE_CHECK"] = "1"

    report: dict[str, Any] = {
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "python": sys.version,
        "python_version_supported": is_supported_python_version(sys.version_info[:2]),
        "platform": platform.platform(),
        "heocr_models_cache": str(cache),
        "modules": {
            "heocr": module_status("heocr"),
            "numpy": module_status("numpy"),
            "onnxruntime": module_status("onnxruntime"),
            "pillow": module_status("PIL", "Pillow"),
            "opencv": module_status("cv2", "opencv-python-headless"),
        },
        "tesseract": tesseract_status(explicit_tesseract),
    }

    try:
        import heocr
        report["heocr_version"] = importlib.metadata.version("heocr")
        report["heocr_extract_api"] = callable(getattr(heocr, "extract", None))
        from heocr import models
        report["models"] = {
            "handwriting_line_reader": model_status(models, "HANDWRITING_READER"),
            "page_segmenter_onnx": model_status(models, "HANDWRITING_SEGMENTER_ONNX"),
        }
    except Exception as exc:
        report["heocr_import_error"] = f"{type(exc).__name__}: {exc}"
        report["models"] = {
            "handwriting_line_reader": {"status": "unavailable"},
            "page_segmenter_onnx": {"status": "unavailable"},
        }

    report["capabilities"] = derive_capabilities(report)
    report["notes"] = [
        "This probe verifies package and model integrity only; it does not measure OCR accuracy.",
        "The bundled handwriting line reader is separate from the optional whole-page manuscript segmenter.",
        "The ONNX page segmenter is accepted only after HeOCR's own model registry verifies its SHA-256.",
        "Tesseract must have Hebrew data; English data is recommended for HeOCR's number rereads.",
    ]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the isolated HeOCR environment without downloading anything")
    parser.add_argument("--root", required=True, help="Kitav Lab root")
    parser.add_argument("--tesseract", help="Optional explicit tesseract executable")
    parser.add_argument("--output", help="Optional JSON output path")
    args = parser.parse_args()
    report = build_report(Path(args.root), args.tesseract)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["capabilities"]["recommended_install_status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
