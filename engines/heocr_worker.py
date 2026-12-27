# -*- coding: utf-8 -*-
"""Run the official HeOCR 0.4.23 pipeline on a page and on each Kitav line crop.

The page route is HeOCR's own automatic document route. Each crop is supplied as
an individual one-line image so HeOCR can select its bundled handwriting line
reader when the print readers do not fit. No undocumented API flags are passed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(x) for x in value]
    if hasattr(value, "to_dict"):
        try:
            return _jsonable(value.to_dict())
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        try:
            return _jsonable(vars(value))
        except Exception:
            pass
    return str(value)


def _document_record(doc: Any) -> dict[str, Any]:
    text = getattr(doc, "text", "") or ""
    unread = _jsonable(getattr(doc, "unread", None))
    raw = None
    if callable(getattr(doc, "to_json", None)):
        try:
            raw = doc.to_json()
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except json.JSONDecodeError:
                    raw = {"raw_json_text": raw}
            raw = _jsonable(raw)
        except Exception as exc:
            raw = {"export_error": f"{type(exc).__name__}: {exc}"}
    route_hints: list[dict[str, str]] = []
    confidence_hints: list[dict[str, str]] = []

    def walk(node: Any, prefix: str = "") -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                key_s = str(key)
                normalized_key = key_s.casefold().replace("-", "_")
                if any(token in normalized_key for token in ("route", "tool", "engine", "model")):
                    if isinstance(value, (str, int, float, bool)):
                        route_hints.append({"path": f"{prefix}.{key_s}".strip("."), "value": str(value)[:300]})
                if ("confidence" in normalized_key or normalized_key in {"conf", "conf_score"}):
                    if isinstance(value, (str, int, float, bool)):
                        confidence_hints.append({"path": f"{prefix}.{key_s}".strip("."), "value": str(value)[:100]})
                walk(value, f"{prefix}.{key_s}".strip("."))
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, f"{prefix}[{index}]")

    walk(raw)
    result = {"text": str(text), "char_count": len(str(text)), "word_count": len(str(text).split()),
              "unread": unread, "document_record": raw, "route_hints": route_hints,
              "confidence_hints": confidence_hints}
    return result


def _safe_alto(doc: Any, image_path: Path, target: Path) -> str | None:
    method = getattr(doc, "to_alto", None)
    if not callable(method):
        return "to_alto_not_available"
    try:
        value = method(str(image_path))
        if isinstance(value, str):
            target.write_text(value, encoding="utf-8")
            return None
        return f"to_alto_returned_{type(value).__name__}"
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_tesseract_tsv_support(tesseract_path: str | None, overlay_root: Path) -> dict[str, Any]:
    """Verify TSV output and, when needed, create a local non-invasive tessdata overlay.

    Some Tesseract packages keep language models but omit configs/tsv. HeOCR
    needs that config when it stages its pinned Hebrew model. The overlay copies
    local language models and configuration files; it never changes the system
    Tesseract installation.
    """
    if not tesseract_path:
        return {"status": "not_requested"}
    try:
        listing = subprocess.run(
            [str(tesseract_path), "--list-langs"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
        )
        combined = (listing.stdout or "") + "\n" + (listing.stderr or "")
        match = re.search(r"""List of available languages in ["'](.+?)["']""", combined)
        if listing.returncode != 0 or match is None:
            return {"status": "tessdata_path_unknown", "detail": combined[-1200:]}
        source = Path(match.group(1)).expanduser().resolve()
        if not source.is_dir():
            return {"status": "tessdata_directory_missing", "detail": str(source)}

        def probe_tsv(tessdata_dir: Path, language: str) -> tuple[bool, str]:
            """Run Tesseract's TSV renderer against a local blank image."""
            with tempfile.TemporaryDirectory(prefix="kitav-tesseract-tsv-") as temporary:
                temporary_path = Path(temporary)
                image_path = temporary_path / "probe.pgm"
                image_path.write_text(
                    "P2\n16 16\n255\n" + " ".join(["255"] * 256) + "\n",
                    encoding="ascii",
                )
                output_base = temporary_path / "probe"
                try:
                    probe = subprocess.run(
                        [
                            str(tesseract_path), str(image_path), str(output_base),
                            "--tessdata-dir", str(tessdata_dir), "-l", language,
                            "--psm", "6", "tsv",
                        ],
                        capture_output=True, text=True, encoding="utf-8",
                        errors="replace", timeout=30,
                    )
                except Exception as exc:
                    return False, f"{type(exc).__name__}: {exc}"
                tsv_output = output_base.with_suffix(".tsv")
                if probe.returncode != 0 or not tsv_output.is_file():
                    detail = ((probe.stderr or "") + "\n" + (probe.stdout or ""))[-1600:]
                    return False, detail or f"Tesseract exited with code {probe.returncode} without TSV output."
                if not tsv_output.read_text(encoding="utf-8-sig", errors="replace").lstrip().startswith("level\t"):
                    return False, "Tesseract created a TSV file but its header is missing or invalid."
                return True, ""

        native_tsv = source / "configs" / "tsv"
        if native_tsv.is_file():
            languages = sorted(path.stem for path in source.glob("*.traineddata"))
            if not languages:
                return {"status": "native_has_no_language_models", "detail": str(source)}
            test_language = "heb" if "heb" in languages else ("eng" if "eng" in languages else languages[0])
            ready, detail = probe_tsv(source, test_language)
            if not ready:
                return {
                    "status": "native_probe_failed",
                    "detail": detail,
                    "tessdata_dir": str(source),
                }
            return {
                "status": "ready_native", "mode": "native",
                "tessdata_dir": str(source), "tsv_config": "present",
                "probe_language": test_language,
            }

        overlay_root.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(str(source).encode("utf-8", "replace")).hexdigest()[:16]
        overlay = overlay_root / key
        overlay.mkdir(parents=True, exist_ok=True)

        copied_models = 0
        for source_model in source.glob("*.traineddata"):
            target_model = overlay / source_model.name
            try:
                stale = (
                    not target_model.is_file()
                    or _hash(target_model) != _hash(source_model)
                )
                if stale:
                    shutil.copy2(source_model, target_model)
                copied_models += 1
            except OSError as exc:
                return {"status": "overlay_copy_failed", "detail": f"{source_model.name}: {exc}"}

        for folder_name in ("configs", "tessconfigs"):
            source_folder = source / folder_name
            if source_folder.is_dir():
                try:
                    shutil.copytree(source_folder, overlay / folder_name, dirs_exist_ok=True)
                except OSError as exc:
                    return {"status": "overlay_copy_failed", "detail": f"{folder_name}: {exc}"}

        tsv_config = overlay / "configs" / "tsv"
        if not tsv_config.is_file() and (overlay / "tessconfigs" / "tsv").is_file():
            tsv_config.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(overlay / "tessconfigs" / "tsv", tsv_config)
        if not tsv_config.is_file():
            tsv_config.parent.mkdir(parents=True, exist_ok=True)
            tsv_config.write_text("tessedit_create_tsv 1\n", encoding="ascii")

        languages = sorted(path.stem for path in overlay.glob("*.traineddata"))
        if not languages:
            return {"status": "overlay_has_no_language_models", "detail": str(source)}
        test_language = "heb" if "heb" in languages else ("eng" if "eng" in languages else languages[0])

        # Exercise the exact output format before exposing the overlay to HeOCR.
        ready, detail = probe_tsv(overlay, test_language)
        if not ready:
            return {
                "status": "overlay_probe_failed",
                "detail": detail,
                "overlay_dir": str(overlay),
            }

        return {
            "status": "ready_overlay", "mode": "local_overlay",
            "tessdata_dir": str(overlay), "source_tessdata_dir": str(source),
            "overlay_dir": str(overlay), "tsv_config": "created",
            "language_models_copied": copied_models, "probe_language": test_language,
        }
    except Exception as exc:
        return {"status": "setup_failed", "detail": f"{type(exc).__name__}: {exc}"}

def inspect_heocr_models(models_module: Any | None = None) -> dict[str, Any]:
    """Inspect HeOCR's checksum-pinned released models without downloading anything."""
    if models_module is None:
        try:
            from heocr import models as models_module  # type: ignore[no-redef]
        except Exception as exc:
            return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}",
                    "handwriting_line_reader": {"status": "unavailable"},
                    "page_segmenter_onnx": {"status": "unavailable"}}
    result: dict[str, Any] = {"status": "checked"}
    for key, model_attr in (("handwriting_line_reader", "HANDWRITING_READER"),
                            ("page_segmenter_onnx", "HANDWRITING_SEGMENTER_ONNX")):
        try:
            model = getattr(models_module, model_attr)
            path = Path(models_module.locate(model)).resolve()
            result[key] = {"status": "verified", "path": str(path),
                           "size_bytes": path.stat().st_size,
                           "sha256": _hash(path), "expected_sha256": model.sha256,
                           "public_id": getattr(model, "public_id", model.name)}
        except Exception as exc:
            result[key] = {"status": "missing_or_invalid", "reason": f"{type(exc).__name__}: {exc}"}
    try:
        import onnxruntime
        result["onnxruntime"] = {"status": "available", "version": getattr(onnxruntime, "__version__", "unknown")}
    except Exception as exc:
        result["onnxruntime"] = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
    result["line_reader_ready"] = result.get("handwriting_line_reader", {}).get("status") == "verified"
    result["page_reader_ready"] = (result["line_reader_ready"]
                                    and result.get("page_segmenter_onnx", {}).get("status") == "verified"
                                    and result.get("onnxruntime", {}).get("status") == "available")
    return result


def _crop_polygon(image: Image.Image, polygon: Any, padding: int = 5) -> Image.Image | None:
    """Crop a polygonal R4d line region, masking pixels outside the line to white."""
    from PIL import ImageDraw
    try:
        points = [(float(p[0]), float(p[1])) for p in polygon]
    except Exception:
        return None
    if len(points) < 3:
        return None
    width, height = image.size
    x0 = max(0, int(min(p[0] for p in points)) - padding)
    y0 = max(0, int(min(p[1] for p in points)) - padding)
    x1 = min(width, int(max(p[0] for p in points)) + padding + 1)
    y1 = min(height, int(max(p[1] for p in points)) + padding + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    local_points = [(x - x0, y - y0) for x, y in points]
    crop = image.crop((x0, y0, x1, y1)).convert("RGB")
    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).polygon(local_points, fill=255)
    white = Image.new("RGB", crop.size, "white")
    white.paste(crop, mask=mask)
    return white


def run_heocr(image_path: Path, output_dir: Path, engine_root: Path,
              tesseract_path: str | None = None, max_lines: int = 0,
              heocr_module: Any | None = None, r4d_geometry_path: Path | None = None,
              heocr_models_module: Any | None = None) -> dict[str, Any]:
    run_started = time.perf_counter()
    image_path = image_path.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HEOCR_NO_UPDATE_CHECK"] = "1"
    # Keep model files inside the lab, not in the user's global cache.
    model_cache = engine_root.resolve().parent / "models" / "heocr-cache"
    model_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HEOCR_MODELS"] = str(model_cache)
    # The installer prefetches the optional page segmenter. Tests run offline and
    # never trigger an implicit download on first use.
    os.environ["HF_HUB_OFFLINE"] = "1"
    tesseract_tsv_support = prepare_tesseract_tsv_support(
        tesseract_path,
        engine_root.resolve().parent / "models" / "tesseract-tsv-overlay",
    ) if tesseract_path else {"status": "not_requested"}
    effective_tesseract_path = None
    if tesseract_path and tesseract_tsv_support.get("status") in {"ready_native", "ready_overlay"}:
        resolved_tesseract = str(Path(tesseract_path).resolve())
        effective_tesseract_path = resolved_tesseract
        os.environ["HEOCR_TESSERACT"] = resolved_tesseract
        os.environ["TESSDATA_PREFIX"] = tesseract_tsv_support["tessdata_dir"]
        os.environ["PATH"] = str(Path(resolved_tesseract).parent) + os.pathsep + os.environ.get("PATH", "")
    elif tesseract_path:
        # Do not silently hand HeOCR a known-broken TSV installation. Its
        # route will report OCR as unavailable; Kitav's plain-text Tesseract
        # route remains independent and can still return text.
        os.environ.pop("HEOCR_TESSERACT", None)
    # Keep the host's TESSDATA_PREFIX unchanged unless a verified local overlay
    # (or a native configs/tsv folder) was found. Never point it at a partial
    # Hebrew-only Kitav folder.

    sys.path.insert(0, str(engine_root.resolve()))
    if heocr_module is None:
        import heocr as heocr_module  # type: ignore[no-redef]

    try:
        version = importlib.metadata.version("heocr")
    except Exception:
        version = "unknown"

    model_inventory = inspect_heocr_models(heocr_models_module)
    page_auto_enabled = bool(model_inventory.get("page_reader_ready"))
    line_reader_ready = bool(model_inventory.get("line_reader_ready"))
    page_call_options = {
        "ocr_lang": "heb", "handwriting_lines": True,
        "handwriting_auto_page": page_auto_enabled,
        "handwriting_auto_line": False,
        # CRNN word confidence requires a separate caller-supplied CRNN model.
        # Kitav does not enable that optional feature without a verified model.
        "crnn_word_confidence": False,
    }
    line_call_options = {
        "ocr_lang": "heb", "handwriting_lines": True,
        "handwriting_auto_page": False,
        # These images are already single-line crops. Enable the built-in
        # handwriting reader only when its pinned weights are verified.
        "handwriting_auto_line": line_reader_ready,
        "crnn_word_confidence": False,
    }
    if effective_tesseract_path:
        page_call_options["tesseract"] = effective_tesseract_path
        line_call_options["tesseract"] = effective_tesseract_path

    result: dict[str, Any] = {
        "status": "success", "engine": "HeOCR", "version": version,
        "package_scope": "whole-page automatic route + one-line handwriting-first reads",
        "model_inventory": model_inventory,
        "tesseract_tsv_support": tesseract_tsv_support,
        "crnn_word_confidence": {
            "enabled": False,
            "reason": "No separately supplied and verified CRNN model is configured.",
        },
        "page_call_options": {**page_call_options, "tesseract": "configured" if effective_tesseract_path else "not_configured_for_heocr"},
        "line_call_options": {**line_call_options, "tesseract": "configured" if effective_tesseract_path else "not_configured_for_heocr"},
        "handwriting_route_policy": (
            "Whole-page manuscript route is enabled only when the checksum-pinned ONNX "
            "segmenter and ONNX Runtime are verified locally. The dedicated one-line "
            "handwriting route is enabled only when the pinned reader is verified; "
            "ordinary OCR remains the fallback. CRNN word-confidence mode is disabled "
            "unless a separate local CRNN model is explicitly configured."
        ),
        "source_sha256": _hash(image_path), "whole_page": {}, "line_reads": [],
        "warnings": ["Confidence and route metadata are diagnostic, not a verified accuracy score.",
                     "Confidence hints are raw model metadata when exposed; they are not calibrated probabilities."],
    }
    if not page_auto_enabled:
        result["warnings"].append(
            "Whole-page manuscript segmentation was not enabled because the verified ONNX page segmenter/runtime is unavailable. "
            "The whole-page OCR and per-line handwriting reader tests still run separately."
        )
    if not line_reader_ready:
        result["warnings"].append(
            "The pinned handwriting line reader is unavailable or not verified; line crops will use ordinary OCR fallback."
        )
    if tesseract_path and tesseract_tsv_support.get("status") == "ready_overlay":
        result["warnings"].append(
            "The installed Tesseract lacked configs/tsv. Kitav created and tested a local tessdata overlay; "
            "the system Tesseract installation was not modified."
        )
    elif tesseract_path and tesseract_tsv_support.get("status") not in {"ready_native", "ready_overlay"}:
        result["warnings"].append(
            "Tesseract TSV support could not be verified. HeOCR was not given this executable explicitly; "
            "see tesseract_tsv_support for the diagnostic."
        )

    # Whole-page route: this may use page layout plus OCR, it is not the same as
    # the dedicated one-line handwriting reader.
    whole_page_started = time.perf_counter()
    try:
        page_doc = heocr_module.extract(str(image_path), **page_call_options)
        page_record = _document_record(page_doc)
        result["whole_page"] = page_record
        alto_error = _safe_alto(page_doc, image_path, output_dir / "whole_page.alto.xml")
        if alto_error:
            result["whole_page"]["alto_export_note"] = alto_error
        (output_dir / "whole_page.json").write_text(
            json.dumps(page_record, ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / "whole_page.txt").write_text(page_record["text"], encoding="utf-8")
    except Exception as exc:
        result["whole_page"] = {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        result["whole_page_runtime_seconds"] = round(time.perf_counter() - whole_page_started, 6)

    # The same local hybrid segmenter used by the lab prepares the line crops.
    segmentation_started = time.perf_counter()
    try:
        from segmentation_lab.hybrid import segment_page_hybrid
        with Image.open(image_path) as opened:
            page_image = ImageOps.exif_transpose(opened).convert("RGB")
        entries, segmentation_diagnostics = segment_page_hybrid(page_image)
        result["segmentation_runtime_seconds"] = round(time.perf_counter() - segmentation_started, 6)
        detected_line_count = len(entries)
        line_root = output_dir / "lines"
        line_root.mkdir(parents=True, exist_ok=True)
        if max_lines > 0:
            entries = entries[:max_lines]
        result["segmentation"] = segmentation_diagnostics
        result["line_count_detected"] = detected_line_count
        result["line_count_supplied"] = len(entries)
        result["line_crop_limit"] = max_lines
        for index, entry in enumerate(entries, 1):
            crop = entry.get("crop")
            if crop is None:
                result["line_reads"].append({"index": index, "status": "skipped", "reason": "crop_missing",
                                             "runtime_seconds": 0.0})
                continue
            crop_path = line_root / f"line_{index:03d}.png"
            crop.convert("RGB").save(crop_path, format="PNG", optimize=True)
            row: dict[str, Any] = {
                "index": index, "status": "success", "bbox": _jsonable(entry.get("bbox")),
                "polygon": _jsonable(entry.get("polygon")), "crop": str(crop_path.relative_to(output_dir)),
                "crop_sha256": _hash(crop_path),
            }
            line_started = time.perf_counter()
            try:
                line_doc = heocr_module.extract(str(crop_path), **line_call_options)
                row.update(_document_record(line_doc))
                alto_error = _safe_alto(line_doc, crop_path, line_root / f"line_{index:03d}.alto.xml")
                if alto_error:
                    row["alto_export_note"] = alto_error
            except Exception as exc:
                row.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
            finally:
                row["runtime_seconds"] = round(time.perf_counter() - line_started, 6)
            result["line_reads"].append(row)

        all_lines_text = "\n".join(
            (x.get("text") or "") if x.get("status") == "success" else ""
            for x in result["line_reads"])
        (output_dir / "line_text.txt").write_text(all_lines_text, encoding="utf-8")
        result["line_evaluation_complete"] = (
            len(entries) == detected_line_count
            and len(result["line_reads"]) == len(entries)
            and all(row.get("status") not in {"skipped", "not_run", "not_evaluated"}
                    for row in result["line_reads"])
        )
        (output_dir / "line_reads.json").write_text(
            json.dumps({"segmentation": segmentation_diagnostics,
                        "line_count_detected": detected_line_count,
                        "line_count_supplied": len(entries),
                        "line_evaluation_complete": result["line_evaluation_complete"],
                        "lines": result["line_reads"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        result["line_segmentation_error"] = f"{type(exc).__name__}: {exc}"
        result["line_segmentation_traceback"] = traceback.format_exc()
        result.setdefault("segmentation_runtime_seconds", round(time.perf_counter() - segmentation_started, 6))

    # If R4d geometry is available, evaluate HeOCR on exactly those predicted
    # line polygons too. This makes the segmentation-vs-recognition comparison
    # direct, without treating R3h synthetic-font text as handwriting truth.
    if r4d_geometry_path and Path(r4d_geometry_path).is_file():
        try:
            geometry = json.loads(Path(r4d_geometry_path).read_text(encoding="utf-8"))
            geometry_lines = geometry.get("lines", []) if isinstance(geometry, dict) else []
            with Image.open(image_path) as opened:
                r4d_page = ImageOps.exif_transpose(opened).convert("RGB")
            r4d_root = output_dir / "r4d_lines"
            r4d_root.mkdir(parents=True, exist_ok=True)
            r4d_records = []
            for index, line in enumerate(geometry_lines, 1):
                crop = _crop_polygon(r4d_page, line.get("polygon"))
                if crop is None:
                    r4d_records.append({"index": index, "status": "skipped", "reason": "invalid_or_missing_polygon"})
                    continue
                crop_path = r4d_root / f"line_{index:03d}.png"
                crop.save(crop_path, format="PNG", optimize=True)
                row = {"index": index, "status": "success", "order": line.get("order"),
                       "region_ids": line.get("region_ids"), "line_type": line.get("line_type"),
                       "polygon": line.get("polygon"), "crop": str(crop_path.relative_to(output_dir)),
                       "crop_sha256": _hash(crop_path)}
                r4d_started = time.perf_counter()
                try:
                    line_doc = heocr_module.extract(str(crop_path), **line_call_options)
                    row.update(_document_record(line_doc))
                except Exception as exc:
                    row.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
                finally:
                    row["runtime_seconds"] = round(time.perf_counter() - r4d_started, 6)
                r4d_records.append(row)
            result["r4d_line_reads"] = r4d_records
            result["r4d_line_count_supplied"] = len(geometry_lines)
            result["r4d_line_read_success_count"] = sum(x.get("status") == "success" for x in r4d_records)
            (output_dir / "r4d_line_reads.json").write_text(
                json.dumps({"geometry_source": str(r4d_geometry_path), "lines": r4d_records},
                           ensure_ascii=False, indent=2), encoding="utf-8")
            (output_dir / "r4d_line_text.txt").write_text(
                "\n".join(
                    (x.get("text") or "") if x.get("status") == "success" else ""
                    for x in r4d_records
                ),
                encoding="utf-8")
        except Exception as exc:
            result["r4d_line_read_error"] = f"{type(exc).__name__}: {exc}"

    successful_lines = [x for x in result["line_reads"] if x.get("status") == "success"]
    result["line_read_success_count"] = len(successful_lines)
    result["line_read_error_count"] = len(result["line_reads"]) - len(successful_lines)
    result["blank_line_read_count"] = sum(
        x.get("status") == "success" and not (x.get("text") or "").strip()
        for x in result["line_reads"]
    )
    result["line_ocr_total_runtime_seconds"] = round(
        sum(float(x.get("runtime_seconds", 0.0)) for x in result["line_reads"]), 6
    )
    attempted_line_times = [
        float(x.get("runtime_seconds", 0.0)) for x in result["line_reads"]
        if x.get("status") in {"success", "error"}
    ]
    result["line_ocr_average_runtime_seconds"] = (
        round(sum(attempted_line_times) / len(attempted_line_times), 6)
        if attempted_line_times else None
    )
    confidence_records = [result.get("whole_page", {})] + result["line_reads"]
    result["confidence_metadata_count"] = sum(
        len(record.get("confidence_hints", [])) for record in confidence_records
        if isinstance(record, dict)
    )
    result["text_from_line_crops"] = "\n".join(
        (x.get("text") or "") if x.get("status") == "success" else ""
        for x in result["line_reads"]
    )
    whole_text = result.get("whole_page", {}).get("text")
    result["readability_summary"] = {
        "whole_page_characters": len(whole_text or ""),
        "line_crops_with_text": sum(bool(x.get("text")) for x in successful_lines),
        "line_crops_supplied": len(result.get("line_reads", [])),
        "line_reader_verified": bool(model_inventory.get("line_reader_ready")),
        "page_reader_verified": bool(model_inventory.get("page_reader_ready")),
        "tesseract_configured": bool(tesseract_path),
    }
    # A completed call with no useful content is still a completed diagnostic,
    # but never mark it as a successful OCR reading.
    has_text = bool(whole_text and whole_text.strip()) or any(x.get("text", "").strip() for x in successful_lines)
    result["status"] = "success" if has_text else "no_reading"
    result["run_duration_seconds"] = round(time.perf_counter() - run_started, 6)
    (output_dir / "worker_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HeOCR page and handwriting-line tests")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--engine-root", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--tesseract")
    parser.add_argument("--max-lines", type=int, default=0, help="0 means all detected lines")
    parser.add_argument("--r4d-geometry", help="Optional R4d heocr-engine geometry.json for direct line-crop comparison")
    args = parser.parse_args()
    try:
        result = run_heocr(Path(args.image), Path(args.output), Path(args.engine_root),
                           args.tesseract, args.max_lines,
                           r4d_geometry_path=Path(args.r4d_geometry) if args.r4d_geometry else None)
        print(json.dumps({"status": result["status"], "version": result["version"],
                          "line_count": result.get("line_count_supplied"),
                          "line_read_success_count": result.get("line_read_success_count")},
                         ensure_ascii=False))
        return 0 if result["status"] in {"success", "no_reading"} else 1
    except Exception as exc:
        failed = {"status": "error", "engine": "HeOCR", "reason": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc()}
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output) / "worker_result.json").write_text(
            json.dumps(failed, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(failed, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
