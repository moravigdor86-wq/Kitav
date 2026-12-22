# -*- coding: utf-8 -*-
"""Run the official HeOCR 0.4.22 pipeline on a page and on each Kitav line crop.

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
import shutil
import sys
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

    def walk(node: Any, prefix: str = "") -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                key_s = str(key)
                if any(token in key_s.casefold() for token in ("route", "tool", "engine", "model")):
                    if isinstance(value, (str, int, float, bool)):
                        route_hints.append({"path": f"{prefix}.{key_s}".strip("."), "value": str(value)[:300]})
                walk(value, f"{prefix}.{key_s}".strip("."))
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, f"{prefix}[{index}]")

    walk(raw)
    result = {"text": str(text), "char_count": len(str(text)), "word_count": len(str(text).split()),
              "unread": unread, "document_record": raw, "route_hints": route_hints}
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
    if tesseract_path:
        resolved_tesseract = str(Path(tesseract_path).resolve())
        os.environ["HEOCR_TESSERACT"] = resolved_tesseract
        os.environ["PATH"] = str(Path(resolved_tesseract).parent) + os.pathsep + os.environ.get("PATH", "")
    # Do not point TESSDATA_PREFIX at Kitav's partial Hebrew-only folder. HeOCR
    # needs Tesseract's configs/tsv and may also use eng for number rereading.

    sys.path.insert(0, str(engine_root.resolve()))
    if heocr_module is None:
        import heocr as heocr_module  # type: ignore[no-redef]

    try:
        version = importlib.metadata.version("heocr")
    except Exception:
        version = "unknown"

    model_inventory = inspect_heocr_models(heocr_models_module)
    page_auto_enabled = bool(model_inventory.get("page_reader_ready"))
    page_call_options = {
        "ocr_lang": "heb", "handwriting_lines": True,
        "handwriting_auto_page": page_auto_enabled,
        "handwriting_auto_line": False,
    }
    line_call_options = {
        "ocr_lang": "heb", "handwriting_lines": True,
        "handwriting_auto_page": False,
        # These images are already single-line crops. Ask the bundled line
        # handwriting reader first, with the ordinary OCR fallback retained.
        "handwriting_auto_line": True,
    }
    if tesseract_path:
        page_call_options["tesseract"] = str(Path(tesseract_path).resolve())
        line_call_options["tesseract"] = str(Path(tesseract_path).resolve())

    result: dict[str, Any] = {
        "status": "success", "engine": "HeOCR", "version": version,
        "package_scope": "whole-page automatic route + one-line handwriting-first reads",
        "model_inventory": model_inventory,
        "page_call_options": {**page_call_options, "tesseract": "configured" if tesseract_path else "PATH/default"},
        "line_call_options": {**line_call_options, "tesseract": "configured" if tesseract_path else "PATH/default"},
        "handwriting_route_policy": (
            "Whole-page manuscript route is enabled only when the checksum-pinned ONNX "
            "segmenter and ONNX Runtime are verified locally. Individual line crops use "
            "the bundled handwriting reader first, then retain ordinary OCR fallback."
        ),
        "source_sha256": _hash(image_path), "whole_page": {}, "line_reads": [],
        "warnings": ["Confidence and route metadata are diagnostic, not a verified accuracy score."],
    }
    if not page_auto_enabled:
        result["warnings"].append(
            "Whole-page manuscript segmentation was not enabled because the verified ONNX page segmenter/runtime is unavailable. "
            "The whole-page OCR and per-line handwriting reader tests still run separately."
        )

    # Whole-page route: this may use page layout plus OCR, it is not the same as
    # the dedicated one-line handwriting reader.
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

    # The same local hybrid segmenter used by the lab prepares the line crops.
    try:
        from segmentation_lab.hybrid import segment_page_hybrid
        with Image.open(image_path) as opened:
            page_image = ImageOps.exif_transpose(opened).convert("RGB")
        entries, segmentation_diagnostics = segment_page_hybrid(page_image)
        line_root = output_dir / "lines"
        line_root.mkdir(parents=True, exist_ok=True)
        if max_lines > 0:
            entries = entries[:max_lines]
        result["segmentation"] = segmentation_diagnostics
        result["line_count_supplied"] = len(entries)
        for index, entry in enumerate(entries, 1):
            crop = entry.get("crop")
            if crop is None:
                result["line_reads"].append({"index": index, "status": "skipped", "reason": "crop_missing"})
                continue
            crop_path = line_root / f"line_{index:03d}.png"
            crop.convert("RGB").save(crop_path, format="PNG", optimize=True)
            row: dict[str, Any] = {
                "index": index, "status": "success", "bbox": _jsonable(entry.get("bbox")),
                "polygon": _jsonable(entry.get("polygon")), "crop": str(crop_path.relative_to(output_dir)),
                "crop_sha256": _hash(crop_path),
            }
            try:
                line_doc = heocr_module.extract(str(crop_path), **line_call_options)
                row.update(_document_record(line_doc))
                alto_error = _safe_alto(line_doc, crop_path, line_root / f"line_{index:03d}.alto.xml")
                if alto_error:
                    row["alto_export_note"] = alto_error
            except Exception as exc:
                row.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
            result["line_reads"].append(row)

        all_lines_text = "\n".join(
            (x.get("text") or "") if x.get("status") == "success" else ""
            for x in result["line_reads"])
        (output_dir / "line_text.txt").write_text(all_lines_text, encoding="utf-8")
        (output_dir / "line_reads.json").write_text(
            json.dumps({"segmentation": segmentation_diagnostics,
                        "lines": result["line_reads"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        result["line_segmentation_error"] = f"{type(exc).__name__}: {exc}"
        result["line_segmentation_traceback"] = traceback.format_exc()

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
                try:
                    line_doc = heocr_module.extract(str(crop_path), **line_call_options)
                    row.update(_document_record(line_doc))
                except Exception as exc:
                    row.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
                r4d_records.append(row)
            result["r4d_line_reads"] = r4d_records
            result["r4d_line_count_supplied"] = len(geometry_lines)
            result["r4d_line_read_success_count"] = sum(x.get("status") == "success" for x in r4d_records)
            (output_dir / "r4d_line_reads.json").write_text(
                json.dumps({"geometry_source": str(r4d_geometry_path), "lines": r4d_records},
                           ensure_ascii=False, indent=2), encoding="utf-8")
            (output_dir / "r4d_line_text.txt").write_text(
                "\n".join(x.get("text", "") for x in r4d_records if x.get("status") == "success"),
                encoding="utf-8")
        except Exception as exc:
            result["r4d_line_read_error"] = f"{type(exc).__name__}: {exc}"

    successful_lines = [x for x in result["line_reads"] if x.get("status") == "success"]
    result["line_read_success_count"] = len(successful_lines)
    result["line_read_error_count"] = len(result["line_reads"]) - len(successful_lines)
    result["text_from_line_crops"] = "\n".join(x.get("text", "") for x in successful_lines)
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
