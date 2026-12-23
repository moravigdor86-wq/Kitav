"""CLI for comparing a local OCR result with a human-verified reference JSON."""
from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

from .metrics import (
    character_error_rate, evaluate_document_payloads, line_detection_metrics,
    reading_order_metrics, word_error_rate,
)


def _read_payload(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid UTF-8 JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _adapt_prediction(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Accept either a small direct payload or the full results.json emitted by lab.py."""
    if isinstance(payload.get("text"), str):
        return payload, {
            "format": "direct_text_and_lines",
            "text_source": "text",
            "line_source": "lines" if isinstance(payload.get("lines"), list) else None,
        }

    engines = payload.get("engines")
    if not isinstance(engines, dict):
        raise ValueError(
            "prediction must contain a string 'text' field or the 'engines' object from lab.py results.json"
        )

    heocr = engines.get("heocr") if isinstance(engines.get("heocr"), dict) else {}
    tesseract = engines.get("tesseract") if isinstance(engines.get("tesseract"), dict) else {}
    page_results = tesseract.get("page_results") if isinstance(tesseract.get("page_results"), dict) else {}

    text_candidates = [
        ("heocr.text_from_line_crops", heocr.get("text_from_line_crops")),
        ("heocr.whole_page.text", (heocr.get("whole_page") or {}).get("text")
         if isinstance(heocr.get("whole_page"), dict) else None),
        ("tesseract.page_results.page_psm_6.text",
         (page_results.get("page_psm_6") or {}).get("text")
         if isinstance(page_results.get("page_psm_6"), dict) else None),
        ("tesseract.page_results.page_psm_4.text",
         (page_results.get("page_psm_4") or {}).get("text")
         if isinstance(page_results.get("page_psm_4"), dict) else None),
        ("tesseract.line_text_preview", tesseract.get("line_text_preview")),
    ]
    selected_text = ""
    text_source = "no_nonempty_text_found"
    for source_name, candidate in text_candidates:
        if isinstance(candidate, str) and candidate.strip():
            selected_text = candidate
            text_source = source_name
            break

    automatic_selection = (
        engines.get("automatic_selection")
        if isinstance(engines.get("automatic_selection"), dict) else {}
    )
    selected_engine = automatic_selection.get("selected_engine")
    if selected_engine == "legacy_local_fallback":
        segmentation_order = [
            ("kitav_local_segmentation.predictions", engines.get("kitav_local_segmentation")),
            ("kitav_hybrid_segmentation.predictions", engines.get("kitav_hybrid_segmentation")),
        ]
    else:
        segmentation_order = [
            ("kitav_hybrid_segmentation.predictions", engines.get("kitav_hybrid_segmentation")),
            ("kitav_local_segmentation.predictions", engines.get("kitav_local_segmentation")),
        ]
    line_candidates = [*segmentation_order, ("heocr.line_reads", heocr)]
    selected_lines = None
    line_source = None
    ignored_line_records = 0
    for source_name, container in line_candidates:
        if not isinstance(container, dict) or not isinstance(container.get("predictions", container.get("line_reads")), list):
            continue
        raw_lines = container.get("predictions", container.get("line_reads"))
        selected_lines = [
            row for row in raw_lines
            if isinstance(row, dict) and (row.get("bbox") is not None or row.get("polygon") is not None)
        ]
        ignored_line_records = len(raw_lines) - len(selected_lines)
        line_source = source_name
        break

    adapted: dict[str, Any] = {"text": selected_text}
    if selected_lines is not None:
        adapted["lines"] = selected_lines
    sources = {
        "format": "kitav_lab_results_json",
        "text_source": text_source,
        "line_source": line_source,
        "ignored_line_records_without_geometry": ignored_line_records,
    }
    return adapted, sources


def _collect_ocr_candidates(engines: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Collect independent OCR readings from the lab report, never mixing engines."""
    heocr = engines.get("heocr") if isinstance(engines.get("heocr"), dict) else {}
    tesseract = engines.get("tesseract") if isinstance(engines.get("tesseract"), dict) else {}
    pages = tesseract.get("page_results") if isinstance(tesseract.get("page_results"), dict) else {}
    kraken73 = engines.get("kraken73") if isinstance(engines.get("kraken73"), dict) else {}

    candidates: dict[str, dict[str, str]] = {}

    def add(
        key: str,
        source: str,
        value: Any,
        *,
        coverage_complete: bool = True,
        include_empty: bool = False,
    ) -> None:
        if isinstance(value, str) and (value.strip() or include_empty):
            candidates[key] = {
                "source": source,
                "text": value,
                "coverage_complete": coverage_complete,
            }

    add(
        "heocr_line_crops", "heocr.text_from_line_crops", heocr.get("text_from_line_crops"),
        coverage_complete=(
            heocr.get("line_evaluation_complete") is True
            and _has_complete_line_geometry(heocr.get("line_reads"), heocr.get("line_count_supplied"))
            and not heocr.get("line_segmentation_error")
        ),
        include_empty=(
            heocr.get("line_evaluation_complete") is True
            and _has_complete_line_geometry(heocr.get("line_reads"), heocr.get("line_count_supplied"))
            and not heocr.get("line_segmentation_error")
        ),
    )
    whole_page = heocr.get("whole_page")
    if isinstance(whole_page, dict):
        add(
            "heocr_whole_page", "heocr.whole_page.text", whole_page.get("text"),
            include_empty=isinstance(whole_page.get("text"), str),
        )

    r4d_reads = heocr.get("r4d_line_reads")
    if isinstance(r4d_reads, list):
        r4d_text = "\n".join(
            (str(row.get("text") or "") if row.get("status") == "success" else "")
            for row in r4d_reads
            if isinstance(row, dict)
        )
        add(
            "heocr_on_r4d_crops", "heocr.r4d_line_reads", r4d_text,
            coverage_complete=_has_complete_line_geometry(
                r4d_reads, heocr.get("r4d_line_count_supplied")
            ) and not heocr.get("r4d_line_read_error"),
            include_empty=_has_complete_line_geometry(
                r4d_reads, heocr.get("r4d_line_count_supplied")
            ) and not heocr.get("r4d_line_read_error"),
        )

    for psm in (6, 4):
        row = pages.get(f"page_psm_{psm}")
        if isinstance(row, dict):
            add(
                f"tesseract_page_psm_{psm}",
                f"tesseract.page_results.page_psm_{psm}.text",
                row.get("text"),
                include_empty=(
                    row.get("status") in {"success", "partial"}
                    and isinstance(row.get("text"), str)
                ),
            )
    tesseract_line_rows = tesseract.get("line_reads")
    if isinstance(tesseract_line_rows, list):
        # Use the full ordered line records, not the UI preview which is truncated
        # to a few thousand characters. Empty failed reads remain in their place.
        complete_line_text = "\n".join(
            row.get("text", "") if isinstance(row, dict) and isinstance(row.get("text", ""), str) else ""
            for row in tesseract_line_rows
        )
        add(
            "tesseract_line_crops", "tesseract.line_reads", complete_line_text,
            coverage_complete=(
                tesseract.get("line_evaluation_complete", False) is True
                and _has_complete_line_geometry(
                    tesseract_line_rows, tesseract.get("line_count_detected")
                )
            ),
            include_empty=(
                tesseract.get("line_evaluation_complete", False) is True
                and _has_complete_line_geometry(
                    tesseract_line_rows, tesseract.get("line_count_detected")
                )
            ),
        )
    else:
        # Older reports may only have the 6,000-character preview. Keep it visible,
        # but never treat it as a complete document transcription for ranking.
        add(
            "tesseract_line_crops", "tesseract.line_text_preview", tesseract.get("line_text_preview"),
            coverage_complete=False,
        )
    kraken_reads = kraken73.get("line_reads")
    kraken_complete = (
        kraken73.get("line_evaluation_complete") is True
        and _has_complete_line_geometry(kraken_reads, kraken73.get("line_count_supplied"))
    )
    if isinstance(kraken_reads, list):
        kraken_text = "\\n".join(
            row.get("text", "") if isinstance(row, dict) and row.get("status") == "success" else ""
            for row in kraken_reads
        )
        add(
            "kraken73_line_crops", "kraken73.line_reads", kraken_text,
            coverage_complete=kraken_complete,
            include_empty=kraken_complete,
        )
    return candidates


def _collect_line_candidates(engines: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Collect independent line detections from Kitav and R4d geometry."""
    candidates: dict[str, dict[str, Any]] = {}
    for key, source in (
        ("kitav_local", "kitav_local_segmentation"),
        ("kitav_hybrid", "kitav_hybrid_segmentation"),
    ):
        container = engines.get(source)
        if not isinstance(container, dict) or not isinstance(container.get("predictions"), list):
            continue
        raw = container["predictions"]
        lines = [
            row for row in raw
            if isinstance(row, dict) and (row.get("bbox") is not None or row.get("polygon") is not None)
        ]
        candidates[key] = {
            "source": f"{source}.predictions",
            "lines": lines,
            "coverage_complete": (
                container.get("status") == "success"
                and len(lines) == len(raw)
            ),
            "ignored_records_without_geometry": len(raw) - len(lines),
        }

    r4d = engines.get("r4d")
    geometry = r4d.get("geometry") if isinstance(r4d, dict) else None
    raw_r4d_lines = geometry.get("lines") if isinstance(geometry, dict) else None
    if isinstance(raw_r4d_lines, list):
        lines = [
            row for row in raw_r4d_lines
            if isinstance(row, dict) and (row.get("bbox") is not None or row.get("polygon") is not None)
        ]
        candidates["r4d_geometry"] = {
            "source": "r4d.geometry.lines",
            "lines": lines,
            "coverage_complete": (
                isinstance(r4d, dict)
                and r4d.get("status") == "success"
                and len(lines) == len(raw_r4d_lines)
            ),
            "ignored_records_without_geometry": len(raw_r4d_lines) - len(lines),
        }

    # HeOCR may have evaluated crops cut from R4d geometry even if the separate
    # R4d worker record did not retain a top-level geometry object.
    heocr = engines.get("heocr")
    r4d_reads = heocr.get("r4d_line_reads") if isinstance(heocr, dict) else None
    if isinstance(r4d_reads, list) and "r4d_geometry" not in candidates:
        lines = [
            row for row in r4d_reads
            if isinstance(row, dict) and (row.get("bbox") is not None or row.get("polygon") is not None)
        ]
        if lines:
            candidates["r4d_geometry"] = {
                "source": "heocr.r4d_line_reads",
                "lines": lines,
                "coverage_complete": (
                    _has_complete_line_geometry(
                        r4d_reads, heocr.get("r4d_line_count_supplied")
                    )
                    and not heocr.get("r4d_line_read_error")
                ),
                "ignored_records_without_geometry": len(r4d_reads) - len(lines),
            }
    return candidates


def _has_complete_line_geometry(rows: Any, expected_count: Any) -> bool:
    """Return true only when every expected OCR crop has a usable source box."""
    if not isinstance(rows, list):
        return False
    try:
        expected = len(rows) if expected_count is None else int(expected_count)
    except (TypeError, ValueError):
        return False
    if expected < 0 or len(rows) != expected:
        return False
    # A skipped crop is not a failed OCR read: it was never attempted.
    # An OCR error with valid geometry does count as attempted and is scored as empty text.
    return all(
        isinstance(row, dict)
        and (row.get("bbox") is not None or row.get("polygon") is not None)
        and row.get("status") in {"success", "error"}
        for row in rows
    )


def _collect_ocr_line_candidates(engines: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Collect OCR text associated with detected line geometry from each reader."""
    heocr = engines.get("heocr") if isinstance(engines.get("heocr"), dict) else {}
    tesseract = engines.get("tesseract") if isinstance(engines.get("tesseract"), dict) else {}
    kraken73 = engines.get("kraken73") if isinstance(engines.get("kraken73"), dict) else {}
    candidates: dict[str, dict[str, Any]] = {}

    for key, source, rows, coverage_complete in (
        (
            "heocr_line_crops", "heocr.line_reads", heocr.get("line_reads"),
            heocr.get("line_evaluation_complete") is True
            and _has_complete_line_geometry(heocr.get("line_reads"), heocr.get("line_count_supplied"))
            and not heocr.get("line_segmentation_error"),
        ),
        (
            "heocr_on_r4d_crops", "heocr.r4d_line_reads", heocr.get("r4d_line_reads"),
            _has_complete_line_geometry(heocr.get("r4d_line_reads"), heocr.get("r4d_line_count_supplied"))
            and not heocr.get("r4d_line_read_error"),
        ),
        (
            "tesseract_line_crops", "tesseract.line_reads", tesseract.get("line_reads"),
            tesseract.get("line_evaluation_complete", False) is True
            and _has_complete_line_geometry(
                tesseract.get("line_reads"), tesseract.get("line_count_detected")
            ),
        ),
        (
            "kraken73_line_crops", "kraken73.line_reads", kraken73.get("line_reads"),
            kraken73.get("line_evaluation_complete") is True
            and _has_complete_line_geometry(
                kraken73.get("line_reads"), kraken73.get("line_count_supplied")
            ),
        ),
    ):
        if not isinstance(rows, list):
            continue
        usable = [
            row for row in rows
            if isinstance(row, dict)
            and (row.get("bbox") is not None or row.get("polygon") is not None)
        ]
        if usable or coverage_complete:
            # A fully completed zero-line run is still a meaningful prediction:
            # every human-reference line was missed by the segmentation route.
            candidates[key] = {
                "source": source,
                "lines": usable,
                "coverage_complete": coverage_complete,
                "ignored_records_without_geometry": len(rows) - len(usable),
            }
    return candidates


def _evaluate_line_text(
    reference_lines: list[Any],
    prediction_lines: list[dict[str, Any]],
    matches: list[dict[str, Any]],
    *,
    ignore_whitespace: bool,
    coverage_complete: bool = True,
) -> dict[str, Any]:
    """Score each human-annotated line against the geometrically matched OCR line."""
    if not reference_lines or not all(
        isinstance(line, dict) and isinstance(line.get("text"), str)
        for line in reference_lines
    ):
        return {
            "status": "not_available",
            "reason": "reference lines need a string 'text' field on every line",
        }

    matched_by_reference = {
        pair["reference_index"]: pair for pair in matches
    }
    matched_prediction_indices = {
        int(pair["prediction_index"])
        for pair in matches
        if isinstance(pair.get("prediction_index"), int)
        and 0 <= int(pair["prediction_index"]) < len(prediction_lines)
    }
    unmatched_prediction_indices = [
        index for index in range(len(prediction_lines))
        if index not in matched_prediction_indices
    ]
    total_cer_edits = total_cer_units = 0
    total_wer_edits = total_wer_units = 0
    per_line = []

    not_evaluated_lines = 0
    for reference_index, reference_line in enumerate(reference_lines):
        pair = matched_by_reference.get(reference_index)
        prediction_index = pair["prediction_index"] if pair else None
        prediction_row = prediction_lines[prediction_index] if prediction_index is not None else None
        not_run = (
            (prediction_row is not None and prediction_row.get("status") in {"skipped", "not_run", "not_evaluated"})
            or (pair is None and not coverage_complete)
        )
        expected_text = reference_line["text"]
        if not_run:
            not_evaluated_lines += 1
            per_line.append({
                "reference_index": reference_index,
                "matched": pair is not None,
                "prediction_index": prediction_index,
                "bbox_iou": pair["bbox_iou"] if pair else None,
                "status": "not_evaluated",
                "reason": "line_crop_not_run_or_outside_explicit_crop_limit",
            })
            continue

        prediction_text = ""
        if prediction_row is not None:
            value = prediction_row.get("text")
            prediction_text = value if isinstance(value, str) else ""
        cer = character_error_rate(
            expected_text, prediction_text, ignore_whitespace=ignore_whitespace
        )
        wer = word_error_rate(expected_text, prediction_text)

        if cer["defined"]:
            total_cer_edits += cer["edits"]
            total_cer_units += cer["reference_units"]
        if wer["defined"]:
            total_wer_edits += wer["edits"]
            total_wer_units += wer["reference_units"]

        per_line.append({
            "reference_index": reference_index,
            "matched": pair is not None,
            "prediction_index": prediction_index,
            "bbox_iou": pair["bbox_iou"] if pair else None,
            "status": "evaluated",
            "cer": cer,
            "wer": wer,
        })

    return {
        "status": "evaluated" if coverage_complete else "partially_evaluated",
        "coverage_complete": coverage_complete,
        "cer": {
            "rate": total_cer_edits / total_cer_units if total_cer_units else None,
            "edits": total_cer_edits,
            "reference_units": total_cer_units,
            "defined": total_cer_units > 0,
        },
        "wer": {
            "rate": total_wer_edits / total_wer_units if total_wer_units else None,
            "edits": total_wer_edits,
            "reference_units": total_wer_units,
            "defined": total_wer_units > 0,
        },
        "matched_reference_lines": sum(item["matched"] for item in per_line),
        "unmatched_reference_lines": sum(not item["matched"] for item in per_line if item.get("status") != "not_evaluated"),
        "not_evaluated_reference_lines": not_evaluated_lines,
        "unmatched_prediction_lines": len(unmatched_prediction_indices),
        "unmatched_prediction_indices": unmatched_prediction_indices,
        "per_line": per_line,
    }


def _engine_configuration_metadata(
    engines: dict[str, Any],
    project_version: Any = None,
) -> dict[str, Any]:
    """Keep reproducibility metadata without exposing local paths or document data."""
    heocr = engines.get("heocr") if isinstance(engines.get("heocr"), dict) else {}
    tess = engines.get("tesseract") if isinstance(engines.get("tesseract"), dict) else {}
    r4d = engines.get("r4d") if isinstance(engines.get("r4d"), dict) else {}
    kraken73 = engines.get("kraken73") if isinstance(engines.get("kraken73"), dict) else {}
    model_inventory = heocr.get("model_inventory")
    model_inventory = model_inventory if isinstance(model_inventory, dict) else {}

    heocr_models: dict[str, Any] = {}
    for name in ("handwriting_line_reader", "page_segmenter_onnx"):
        item = model_inventory.get(name)
        if isinstance(item, dict):
            heocr_models[name] = {
                "status": item.get("status"),
                "sha256": item.get("sha256"),
                "expected_sha256": item.get("expected_sha256"),
            }

    r4d_models: dict[str, Any] = {}
    model_files = r4d.get("model_files")
    if isinstance(model_files, dict):
        for name, item in model_files.items():
            if isinstance(item, dict):
                r4d_models[str(name)] = {
                    "sha256": item.get("sha256"),
                    "size_bytes": item.get("size_bytes"),
                    "verified": item.get("verified"),
                }

    return {
        "kitav": {
            "lab_version": project_version,
            "local_segmenter": "kitav_local_v5",
            "hybrid_segmenter": "kitav_hybrid_multiview_curved_v2",
        },
        "heocr": {
            "package_version": heocr.get("version"),
            "models": heocr_models,
        },
        "tesseract": {
            "version": tess.get("version"),
            "hebrew_model_sha256": tess.get("hebrew_model_sha256"),
        },
        "r4d": {
            "kraken_version": r4d.get("kraken_version"),
            "heocr_engine_version": r4d.get("heocr_engine_version"),
            "models": r4d_models,
        },
        "kraken73": {
            "kraken_version": kraken73.get("kraken_version"),
            "model": kraken73.get("model"),
            "model_md5": kraken73.get("model_md5"),
            "model_sha256": kraken73.get("model_sha256"),
        },
    }


def _benchmark_all_engines(
    reference: dict[str, Any],
    engines: dict[str, Any],
    *,
    iou_threshold: float,
    ignore_whitespace: bool,
    project_version: Any = None,
) -> dict[str, Any]:
    """Evaluate every available OCR and line engine against the same local truth."""
    reference_text = reference.get("text")
    if not isinstance(reference_text, str):
        raise ValueError("reference must contain a string field named 'text'")

    engine_configs = _engine_configuration_metadata(engines, project_version)
    ocr_results: dict[str, Any] = {}
    ocr_candidates = _collect_ocr_candidates(engines)
    for key, candidate in ocr_candidates.items():
        scores = evaluate_document_payloads(
            {"text": reference_text},
            {"text": candidate["text"]},
            ignore_whitespace=ignore_whitespace,
        )["text"]
        if key == "heocr_on_r4d_crops":
            configuration = {
                "reader": engine_configs["heocr"],
                "segmentation": engine_configs["r4d"],
            }
        elif key == "heocr_line_crops":
            configuration = {
                "reader": engine_configs["heocr"],
                "segmentation_engine": "kitav_hybrid_multiview_curved_v2",
            }
        elif key == "heocr_whole_page":
            configuration = engine_configs["heocr"]
        elif key == "tesseract_line_crops":
            configuration = {
                "reader": engine_configs["tesseract"],
                "segmentation_engine": "kitav_hybrid_multiview_curved_v2",
            }
        elif key == "kraken73_line_crops":
            configuration = {
                "reader": engine_configs["kraken73"],
                "segmentation_engine": "kitav_hybrid_multiview_curved_v2",
            }
        else:
            configuration = engine_configs["tesseract"]
        ocr_results[key] = {
            "source": candidate["source"],
            "status": "evaluated",
            "character_count": len(candidate["text"]),
            "coverage_complete": candidate.get("coverage_complete", True),
            "engine_metadata": configuration,
            **scores,
        }

    line_results: dict[str, Any] = {}
    ocr_line_results: dict[str, Any] = {}
    reference_lines = reference.get("lines")
    line_candidates = _collect_line_candidates(engines)
    ocr_line_candidates = _collect_ocr_line_candidates(engines)
    if isinstance(reference_lines, list):
        for key, candidate in line_candidates.items():
            line_configuration = (
                engine_configs["r4d"]
                if key == "r4d_geometry"
                else {
                    **engine_configs["kitav"],
                    "selected_segmenter": key,
                }
            )
            geometry_metrics = line_detection_metrics(
                reference_lines, candidate["lines"], iou_threshold=iou_threshold
            )
            line_results[key] = {
                "source": candidate["source"],
                "engine_metadata": line_configuration,
                "coverage_complete": candidate.get("coverage_complete", True),
                "reference_lines": len(reference_lines),
                "ignored_records_without_geometry": candidate["ignored_records_without_geometry"],
                **geometry_metrics,
                "reading_order": reading_order_metrics(
                    reference_lines, candidate["lines"], geometry_metrics["matches"]
                ),
            }
        for key, candidate in ocr_line_candidates.items():
            geometry = line_detection_metrics(
                reference_lines, candidate["lines"], iou_threshold=iou_threshold
            )
            if key == "heocr_on_r4d_crops":
                line_ocr_configuration = {
                    "reader": engine_configs["heocr"],
                    "segmentation": engine_configs["r4d"],
                }
            elif key == "heocr_line_crops":
                line_ocr_configuration = {
                    "reader": engine_configs["heocr"],
                    "segmentation": engine_configs["kitav"],
                    "segmentation_engine": "kitav_hybrid_multiview_curved_v2",
                }
            elif key == "kraken73_line_crops":
                line_ocr_configuration = {
                    "reader": engine_configs["kraken73"],
                    "segmentation": engine_configs["kitav"],
                    "segmentation_engine": "kitav_hybrid_multiview_curved_v2",
                }
            else:
                line_ocr_configuration = {
                    "reader": engine_configs["tesseract"],
                    "segmentation": engine_configs["kitav"],
                    "segmentation_engine": "kitav_hybrid_multiview_curved_v2",
                }
            ocr_line_results[key] = {
                "source": candidate["source"],
                "engine_metadata": line_ocr_configuration,
                "coverage_complete": candidate["coverage_complete"],
                "ignored_records_without_geometry": candidate["ignored_records_without_geometry"],
                "line_detection": (
                    {
                        "precision": geometry["precision"],
                        "recall": geometry["recall"],
                        "f1": geometry["f1"],
                        "true_positive": geometry["true_positive"],
                        "false_positive": geometry["false_positive"],
                        "false_negative": geometry["false_negative"],
                        "reading_order": reading_order_metrics(
                            reference_lines, candidate["lines"], geometry["matches"]
                        ),
                    }
                    if candidate["coverage_complete"]
                    else {
                        "status": "partial_not_comparable",
                        "reason": "OCR line crops were explicitly capped; use the dedicated segmentation table for full-page line F1.",
                        "reading_order": reading_order_metrics(
                            reference_lines, candidate["lines"], geometry["matches"]
                        ),
                    }
                ),
                "text": _evaluate_line_text(
                    reference_lines, candidate["lines"], geometry["matches"],
                    ignore_whitespace=ignore_whitespace,
                    coverage_complete=candidate["coverage_complete"],
                ),
            }
    else:
        line_results["status"] = "not_available"
        line_results["reason"] = "reference JSON has no lines array"

    automatic = engines.get("automatic_selection")
    automatic = automatic if isinstance(automatic, dict) else {}
    selected_engine = automatic.get("selected_engine")
    reference_human_verified = reference.get("human_verified") is True
    selected_line_key = {
        "hybrid_multiview": "kitav_hybrid",
        "hybrid_multiview_low_confidence": "kitav_hybrid",
        "legacy_local_fallback": "kitav_local",
    }.get(selected_engine)

    ocr_ranking = sorted(
        (
            key for key, value in ocr_results.items()
            if reference_human_verified and value["cer"]["defined"] and value.get("coverage_complete") is True
        ),
        key=lambda key: (ocr_results[key]["cer"]["rate"], ocr_results[key]["wer"]["rate"]
                         if ocr_results[key]["wer"]["defined"] else float("inf")),
    )
    line_ranking = sorted(
        (
            key for key, value in line_results.items()
            if reference_human_verified and isinstance(value, dict) and "f1" in value
            and value.get("coverage_complete") is True
        ),
        key=lambda key: (-line_results[key]["f1"], -line_results[key]["recall"], -line_results[key]["precision"]),
    )
    line_ocr_ranking = sorted(
        (
            key for key, value in ocr_line_results.items()
            if reference_human_verified and value.get("coverage_complete") is True
            and value.get("text", {}).get("cer", {}).get("defined")
        ),
        key=lambda key: (
            ocr_line_results[key]["text"]["cer"]["rate"],
            ocr_line_results[key]["text"]["wer"]["rate"]
            if ocr_line_results[key]["text"]["wer"]["defined"] else float("inf"),
        ),
    )
    reading_order_ranking = sorted(
        (
            key for key, value in line_results.items()
            if reference_human_verified and value.get("coverage_complete") is True
            and value.get("reading_order", {}).get("accuracy") is not None
            and value.get("reading_order", {}).get("matched_lines") == len(reference_lines)
        ),
        key=lambda key: -line_results[key]["reading_order"]["accuracy"],
    )

    return {
        "schema": "kitav.multi_engine_benchmark.v1",
        "reference": {
            "character_count": len(reference_text),
            "line_count": len(reference_lines) if isinstance(reference_lines, list) else None,
            "human_verified": bool(reference.get("human_verified", False)),
            "evaluation_status": (
                "reference_marked_human_verified"
                if reference.get("human_verified") is True
                else "reference_not_marked_human_verified"
            ),
        },
        "engine_configurations": engine_configs,
        "ocr_engines": ocr_results,
        "line_detection_engines": line_results,
        "ocr_line_engines": ocr_line_results,
        "rankings": {
            "ocr_by_lowest_cer_then_wer": ocr_ranking,
            "line_detection_by_highest_f1": line_ranking,
            "reading_order_by_highest_accuracy": reading_order_ranking,
            "line_ocr_by_lowest_cer_then_wer": line_ocr_ranking,
        },
        "automatic_selection": {
            "selected_engine": selected_engine,
            "selected_line_detection_result": selected_line_key,
            "selected_result_available": selected_line_key in line_results if selected_line_key else False,
        },
        "interpretation": {
            "lower_cer_wer_is_better": True,
            "higher_line_f1_is_better": True,
            "line_f1_method": "axis_aligned_bbox_iou_not_pixel_mask_f1",
            "r3h_note": "R3h recognition is intentionally not ranked as human handwriting OCR; its current declared scope is synthetic-font/handwriting-style diagnostic use.",
            "privacy": "The metrics report contains no reference or predicted transcript text.",
        },
    }


def _validated_sha256(value: Any, field_name: str) -> str | None:
    """Validate a supplied SHA-256 digest before treating it as source identity."""
    if value is None or value == "":
        return None
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError(f"{field_name} must be a 64-character hexadecimal SHA-256 digest")
    return value.lower()


def _check_source_identity(
    reference: dict[str, Any],
    prediction_payload: dict[str, Any],
) -> dict[str, Any]:
    """Validate source hashes and image dimensions before evaluating line geometry."""
    reference_image = reference.get("image")
    reference_image = reference_image if isinstance(reference_image, dict) else {}
    reference_sha = _validated_sha256(
        reference.get("image_sha256") or reference_image.get("sha256"),
        "reference image SHA-256",
    )
    # If Web Crypto was unavailable, the annotator keeps the pasted expected
    # digest separate from a hash calculated from the selected file.
    expected_sha = _validated_sha256(
        reference_image.get("expected_sha256_from_lab"),
        "expected source image SHA-256",
    )
    sample = prediction_payload.get("sample")
    sample = sample if isinstance(sample, dict) else {}
    prediction_sha = _validated_sha256(
        sample.get("sha256"), "prediction image SHA-256"
    )
    if reference_sha and expected_sha and reference_sha != expected_sha:
        raise ValueError(
            "the computed reference image SHA-256 does not match the expected hash copied from results.json"
        )

    def dimensions(image: dict[str, Any], label: str) -> tuple[int | None, int | None]:
        parsed: list[int | None] = []
        for axis in ("width", "height"):
            raw = image.get(axis)
            if raw is None:
                parsed.append(None)
                continue
            if isinstance(raw, bool):
                raise ValueError(f"{label} image {axis} must be a positive integer")
            try:
                value = int(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{label} image {axis} must be a positive integer") from exc
            if value <= 0 or str(value) != str(raw).strip():
                raise ValueError(f"{label} image {axis} must be a positive integer")
            parsed.append(value)
        width, height = parsed
        if (width is None) != (height is None):
            raise ValueError(f"{label} image width and height must either both be present or both be absent")
        return width, height

    reference_dimensions = dimensions(reference_image, "reference")
    prediction_dimensions = dimensions(sample, "prediction")
    expected_dimensions_record = reference_image.get("expected_dimensions_from_lab")
    expected_dimensions_record = (
        expected_dimensions_record
        if isinstance(expected_dimensions_record, dict) else {}
    )
    expected_dimensions = dimensions(expected_dimensions_record, "expected KITAV source")

    for label, candidate in (
        ("reference and KITAV", (reference_dimensions, prediction_dimensions)),
        ("reference annotation and expected KITAV", (reference_dimensions, expected_dimensions)),
        ("expected KITAV and run report", (expected_dimensions, prediction_dimensions)),
    ):
        left, right = candidate
        if left != (None, None) and right != (None, None) and left != right:
            raise ValueError(
                f"{label} image dimensions do not match after EXIF orientation; "
                "line-coordinate comparisons would be invalid"
            )

    dimensions_status = (
        "verified_match"
        if reference_dimensions != (None, None)
        and prediction_dimensions != (None, None)
        and reference_dimensions == prediction_dimensions
        and (expected_dimensions == (None, None) or expected_dimensions == reference_dimensions)
        else "not_available"
    )

    if reference_sha and prediction_sha:
        if reference_sha != prediction_sha:
            raise ValueError(
                "reference image SHA-256 does not match the source image in lab results.json; "
                "check that both files refer to the exact same image"
            )
        status = "verified_match"
        hash_evidence = "computed_image_digest_matches_run"
    elif expected_sha and prediction_sha:
        if expected_sha != prediction_sha:
            raise ValueError(
                "pasted expected SHA-256 does not match the source image in lab results.json; "
                "check the copied value"
            )
        status = "expected_hash_matches_run"
        hash_evidence = "pasted_hash_matches_run_but_local_image_digest_was_not_computed"
    elif reference_sha or prediction_sha:
        status = "partial_identity"
        hash_evidence = "only_one_computed_image_digest_available"
    elif expected_sha:
        status = "partial_identity"
        hash_evidence = "only_pasted_expected_hash_available"
    else:
        status = "not_available"
        hash_evidence = "no_image_hash_available"

    def dimensions_json(value: tuple[int | None, int | None]) -> dict[str, int] | None:
        width, height = value
        if width is None or height is None:
            return None
        return {"width": width, "height": height}

    return {
        "status": status,
        "reference_sha256": reference_sha,
        "expected_sha256_from_lab": expected_sha,
        "prediction_sha256": prediction_sha,
        "dimensions": {
            "status": dimensions_status,
            "reference": dimensions_json(reference_dimensions),
            "expected_from_lab": dimensions_json(expected_dimensions),
            "prediction": dimensions_json(prediction_dimensions),
            "coordinate_space": "exif_transposed_image_pixels",
        },
        "hash_evidence": hash_evidence,
        "same_source_verified": status == "verified_match",
    }



def _render_html_report(result: dict[str, Any]) -> str:
    """Render a readable local dashboard without exposing transcript text."""
    def esc(value: Any) -> str:
        return html.escape(str(value), quote=True)

    def rate(metric: Any) -> str:
        if not isinstance(metric, dict) or not metric.get("defined") or metric.get("rate") is None:
            return "לא זמין"
        return f'{float(metric["rate"]) * 100:.2f}%'

    def count(value: Any) -> str:
        return esc(value) if value is not None else "—"

    def configuration_label(item: Any) -> str:
        metadata = item.get("engine_metadata") if isinstance(item, dict) else None
        if not isinstance(metadata, dict) or not metadata:
            return "לא תועד"
        return esc(json.dumps(metadata, ensure_ascii=False, sort_keys=True))

    benchmark = result.get("multi_engine_benchmark")
    benchmark = benchmark if isinstance(benchmark, dict) else {}
    identity = result.get("source_identity")
    identity = identity if isinstance(identity, dict) else {}
    reference = benchmark.get("reference")
    reference = reference if isinstance(reference, dict) else {}

    sections: list[str] = []
    if identity:
        status = identity.get("status", "unknown")
        label = {
            "verified_match": "התמונה אומתה — SHA-256 שחושב מקובץ המקור תואם",
            "expected_hash_matches_run": "טביעת ה-SHA שהודבקה תואמת לדוח, אך הדפדפן לא חישב טביעה מקובץ התמונה",
            "partial_identity": "אימות חלקי בלבד — חסרה טביעת מקור באחד הקבצים",
            "not_available": "לא ניתן לאמת את זהות התמונה",
        }.get(status, str(status))
        dimensions = identity.get("dimensions")
        dimensions = dimensions if isinstance(dimensions, dict) else {}
        dimensions_label = (
            "ממדי התמונה תואמים"
            if dimensions.get("status") == "verified_match"
            else "ממדי התמונה לא אומתו"
        )
        dimension_values = dimensions.get("reference") or {}
        dimension_values = dimension_values if isinstance(dimension_values, dict) else {}
        dimensions_text = (
            f'{dimension_values.get("width")}×{dimension_values.get("height")}'
            if dimension_values.get("width") is not None and dimension_values.get("height") is not None
            else "לא זמינים"
        )
        sections.append(
            f'<section><h2>זהות מסמך המקור</h2><p class="status">{esc(label)}</p>'
            f'<p class="hint">{esc(dimensions_label)} · ממדים: {esc(dimensions_text)} פיקסלים</p></section>'
        )

    if benchmark:
        verification = (
            "תמלול שסומן כמאומת אנושית"
            if reference.get("human_verified") is True
            else "אזהרה: קובץ הייחוס לא סומן כמאומת אנושית"
        )
        sections.append(
            '<section><h2>קובץ אמת</h2>'
            f'<p>{esc(verification)}</p>'
            f'<p>תווים בתמלול: <b>{count(reference.get("character_count"))}</b> · '
            f'שורות שסומנו: <b>{count(reference.get("line_count"))}</b></p></section>'
        )

        ocr_rows = []
        for key, item in (benchmark.get("ocr_engines") or {}).items():
            metrics = item if isinstance(item, dict) else {}
            cer = metrics.get("cer", {})
            wer = metrics.get("wer", {})
            ocr_rows.append(
                "<tr>"
                f"<td>{esc(key)}</td><td>{rate(cer)}</td><td>{rate(wer)}</td>"
                f"<td>{count(item.get('character_count'))}</td>"
                f"<td>{'מלא' if item.get('coverage_complete') else 'חלקי'}</td>"
                f"<td class='muted'>{esc(item.get('source', ''))}</td>"
                f"<td class='muted'>{configuration_label(item)}</td>"
                "</tr>"
            )
        sections.append(
            '<section><h2>השוואת זיהוי טקסט — מסמך שלם</h2>'
            '<p class="hint">CER ו-WER נמוכים יותר טובים. המספרים מוצגים כשיעור שגיאה, לא כאחוז דיוק.</p>'
            '<table><thead><tr><th>מנוע</th><th>CER</th><th>WER</th><th>תווים בפלט</th><th>כיסוי</th><th>מקור</th><th>תצורת מנוע ומודלים</th></tr></thead>'
            f'<tbody>{"".join(ocr_rows) or "<tr><td colspan=7>אין תוצאות OCR זמינות</td></tr>"}</tbody></table>'
            '</section>'
        )

        line_rows = []
        for key, item in (benchmark.get("line_detection_engines") or {}).items():
            if not isinstance(item, dict) or "f1" not in item:
                continue
            order = item.get("reading_order") if isinstance(item.get("reading_order"), dict) else {}
            order_cell = (
                f"<td>{float(order['accuracy']) * 100:.2f}%"
                f"<br><small>{order.get('concordant_pairs', 0)} נכון · "
                f"{order.get('discordant_pairs', 0)} שגוי · "
                f"{order.get('predicted_ties', 0)} תיקו</small></td>"
                if order.get("accuracy") is not None
                else '<td class="muted">לא זמין</td>'
            )
            line_rows.append(
                "<tr>"
                f"<td>{esc(key)}</td>"
                f"<td>{float(item.get('precision', 0)) * 100:.2f}%</td>"
                f"<td>{float(item.get('recall', 0)) * 100:.2f}%</td>"
                f"<td><b>{float(item.get('f1', 0)) * 100:.2f}%</b></td>"
                + order_cell
                + f"<td>{count(item.get('true_positive'))} / {count(item.get('false_positive'))} / {count(item.get('false_negative'))}</td>"
                f"<td>{'מלא' if item.get('coverage_complete') else 'חלקי'}</td>"
                f"<td class='muted'>{esc(item.get('source', ''))}</td>"
                f"<td class='muted'>{configuration_label(item)}</td>"
                "</tr>"
            )
        sections.append(
            '<section><h2>השוואת חלוקת שורות</h2>'
            '<p class="hint">P / R / F1 מוצגים כאחוזים. העמודה האחרונה: זיהויים נכונים / עודפים / חסרים.</p>'
            '<table><thead><tr><th>מנוע</th><th>Precision</th><th>Recall</th><th>F1</th><th>סדר קריאה</th><th>TP / FP / FN</th><th>כיסוי</th><th>מקור</th><th>תצורת מנוע ומודלים</th></tr></thead>'
            f'<tbody>{"".join(line_rows) or "<tr><td colspan=9>אין תוצאות חלוקה זמינות</td></tr>"}</tbody></table>'
            '</section>'
        )

        ocr_line_rows = []
        for key, item in (benchmark.get("ocr_line_engines") or {}).items():
            if not isinstance(item, dict):
                continue
            metrics = item.get("text") if isinstance(item.get("text"), dict) else {}
            cer = metrics.get("cer") if isinstance(metrics, dict) else {}
            wer = metrics.get("wer") if isinstance(metrics, dict) else {}
            detection = item.get("line_detection") if isinstance(item.get("line_detection"), dict) else {}
            f1_cell = (
                f"<td>{float(detection['f1']) * 100:.2f}%</td>"
                if "f1" in detection
                else f"<td><span class='muted'>{esc(detection.get('reason', 'לא זמין'))}</span></td>"
            )
            ocr_line_rows.append(
                "<tr>"
                f"<td>{esc(key)}</td><td>{rate(cer)}</td><td>{rate(wer)}</td>"
                f"<td>{count(metrics.get('matched_reference_lines')) if metrics else '—'} / {count(metrics.get('unmatched_reference_lines')) if metrics else '—'} / {count(metrics.get('not_evaluated_reference_lines')) if metrics else '—'}</td>"
                + f1_cell
                + f"<td>{'מלא' if item.get('coverage_complete') else 'חלקי'}</td>"
                + f"<td class='muted'>{configuration_label(item)}</td>"
                + "</tr>"
            )
        per_line_rows = []
        for engine_key, item in (benchmark.get("ocr_line_engines") or {}).items():
            metrics = item.get("text") if isinstance(item, dict) else {}
            metrics = metrics if isinstance(metrics, dict) else {}
            for line in (metrics.get("per_line") or [])[:200]:
                cer = line.get("cer") if isinstance(line.get("cer"), dict) else {}
                wer = line.get("wer") if isinstance(line.get("wer"), dict) else {}
                status = line.get("status", "evaluated")
                if status == "not_evaluated":
                    status_label = "לא הורצה"
                elif line.get("matched"):
                    status_label = "הותאמה"
                else:
                    status_label = "לא נמצאה תיבה"
                iou = line.get("bbox_iou")
                iou_cell = f"<td>{float(iou) * 100:.1f}%</td>" if iou is not None else "<td>—</td>"
                per_line_rows.append(
                    f"<tr><td>{esc(engine_key)}</td>"
                    f"<td>{int(line.get('reference_index', 0)) + 1}</td>"
                    f"<td>{esc(status_label)}</td>"
                    f"{iou_cell}<td>{rate(cer)}</td><td>{rate(wer)}</td></tr>"
                )
        for engine_key, item in (benchmark.get("ocr_line_engines") or {}).items():
            metrics = item.get("text") if isinstance(item, dict) else {}
            metrics = metrics if isinstance(metrics, dict) else {}
            for prediction_index in metrics.get("unmatched_prediction_indices", []):
                per_line_rows.append(
                    f"<tr><td>{esc(engine_key)}</td><td>—</td>"
                    f"<td>זיהוי עודף</td><td>—</td><td>לא זמין</td><td>לא זמין</td></tr>"
                )
        if per_line_rows:
            truncated_note = (
                "<p class='hint'>מוצגות עד 200 שורות לכל מנוע; רשימת המדדים המלאה נמצאת בקובץ JSON.</p>"
            )
            sections.append(
                '<section><h2>פירוט שגיאות לפי שורה</h2>'
                '<p class="hint">הטבלה מזהה את מספר השורה ואת תוצאת המדידה בלבד; תוכן התמלול נשאר מחוץ לדוח.</p>'
                '<table><thead><tr><th>מנוע</th><th>שורת אמת</th><th>מצב</th><th>IoU</th><th>CER</th><th>WER</th></tr></thead>'
                f'<tbody>{"".join(per_line_rows)}</tbody></table>'
                + truncated_note
                + '</section>'
            )

        sections.append(
            '<section><h2>השוואת OCR לפי שורה</h2>'
            '<p class="hint">השורות משויכות לתיבות האמת לפי חפיפה גאומטרית. קריאה ריקה נספרת כשגיאה.</p>'
            '<table><thead><tr><th>מנוע</th><th>CER שורות</th><th>WER שורות</th><th>מותאמות / חסרות / לא נבדקו</th><th>F1 גאומטרי</th><th>כיסוי</th><th>תצורת מנוע ומודלים</th></tr></thead>'
            f'<tbody>{"".join(ocr_line_rows) or "<tr><td colspan=7>אין תוצאות OCR לפי שורה זמינות</td></tr>"}</tbody></table>'
            '</section>'
        )

        rankings = benchmark.get("rankings") if isinstance(benchmark.get("rankings"), dict) else {}
        rank_items = []
        for label, key in (
            ("זיהוי טקסט בעמוד", "ocr_by_lowest_cer_then_wer"),
            ("זיהוי טקסט לפי שורה", "line_ocr_by_lowest_cer_then_wer"),
            ("חלוקת שורות", "line_detection_by_highest_f1"),
            ("סדר קריאה", "reading_order_by_highest_accuracy"),
        ):
            values = rankings.get(key, [])
            rank_items.append(f"<li><b>{esc(label)}:</b> {esc(' ← '.join(values) if values else 'אין דירוג זמין')}</li>")
        automatic = benchmark.get("automatic_selection")
        automatic = automatic if isinstance(automatic, dict) else {}
        sections.append(
            '<section><h2>סיכום ודירוגים</h2><ul>'
            + "".join(rank_items)
            + "</ul>"
            + f'<p>בחירת הנתב האוטומטי: <b>{esc(automatic.get("selected_engine") or "לא זמינה")}</b></p>'
            '</section>'
        )
    else:
        text_metrics = result.get("text") if isinstance(result.get("text"), dict) else {}
        line_metrics = result.get("line_detection") if isinstance(result.get("line_detection"), dict) else {}
        sections.append(
            '<section><h2>תוצאות השוואה</h2>'
            f'<p>CER: <b>{rate(text_metrics.get("cer"))}</b> · WER: <b>{rate(text_metrics.get("wer"))}</b></p>'
            + (
                f'<p>Line F1: <b>{float(line_metrics["f1"]) * 100:.2f}%</b></p>'
                if "f1" in line_metrics
                else '<p>Line F1: <b>לא זמין — לא סופקו תיבות שורות</b></p>'
            )
            + '</section>'
        )

    sections.append(
        '<section class="privacy"><h2>פרטיות ומגבלות</h2>'
        '<p>הדוח מציג מדדים ומקורות בלבד. תוכן התמלול אינו נכלל בדף זה. '
        'Line F1 מחושב לפי IoU של תיבות מלבניות, ולא לפי מסכות פיקסלים. '
        'מדדי OCR לפי שורה מחייבים טקסט אמת לכל שורה שסומנה.</p></section>'
    )

    return (
        '<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>דוח הערכה — KITAV</title><style>'
        'body{font-family:Arial,sans-serif;background:#f2f5f8;color:#182230;margin:0;padding:20px;line-height:1.65}'
        'main{max-width:1120px;margin:auto}header{margin:0 0 18px}h1{font-size:25px;margin:0}h2{font-size:18px;margin:0 0 9px}'
        'section{background:#fff;border:1px solid #dce2e9;border-radius:12px;padding:16px;margin:13px 0;overflow-x:auto}'
        'table{border-collapse:collapse;width:100%;font-size:14px}th,td{border-bottom:1px solid #e5e9ef;padding:8px;text-align:right;vertical-align:top}'
        'th{background:#f6f8fa;white-space:nowrap}.hint,.muted{color:#5b6876;font-size:13px}.status{font-weight:bold}'
        '.privacy{background:#f8fafc}ul{margin:5px 0;padding-right:22px}'
        '@media(max-width:700px){body{padding:8px}section{padding:10px}table{font-size:12px}}'
        '</style></head><body><main><header><h1>דוח הערכה — KITAV</h1>'
        '<p class="muted">דוח מקומי · נוצר מתוך מדדי ההשוואה · אין כאן תמלול של המסמך</p></header>'
        + "".join(sections)
        + '</main></body></html>'
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare local OCR text and line boxes against human-verified reference data."
    )
    parser.add_argument("reference", type=Path, help="local JSON with verified text and optional line boxes")
    parser.add_argument("prediction", type=Path, help="direct prediction JSON or lab.py results.json")
    parser.add_argument("--output", type=Path, help="optional local path for the metrics report")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument(
        "--ignore-whitespace", action="store_true",
        help="remove whitespace for CER (WER always uses normalized word boundaries)",
    )
    args = parser.parse_args(argv)

    try:
        reference = _read_payload(args.reference)
        raw_prediction = _read_payload(args.prediction)
        prediction, prediction_sources = _adapt_prediction(raw_prediction)
        result = evaluate_document_payloads(
            reference, prediction,
            iou_threshold=args.iou_threshold,
            ignore_whitespace=args.ignore_whitespace,
        )
        result["prediction_sources"] = prediction_sources
        if prediction_sources.get("format") == "kitav_lab_results_json":
            result["source_identity"] = _check_source_identity(reference, raw_prediction)
            result["multi_engine_benchmark"] = _benchmark_all_engines(
                reference, raw_prediction["engines"],
                iou_threshold=args.iou_threshold,
                ignore_whitespace=args.ignore_whitespace,
                project_version=raw_prediction.get("version"),
            )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))

    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        requested_target = args.output.expanduser().resolve()
        if requested_target.suffix.lower() == ".html":
            html_target = requested_target
            json_target = requested_target.with_suffix(".json")
        else:
            json_target = requested_target
            html_target = requested_target.with_suffix(".html")
        json_target.parent.mkdir(parents=True, exist_ok=True)
        html_target.parent.mkdir(parents=True, exist_ok=True)
        json_target.write_text(encoded, encoding="utf-8")
        html_target.write_text(_render_html_report(result), encoding="utf-8")
        print(json.dumps({
            "report": str(json_target),
            "html_report": str(html_target),
            "schema": result["schema"],
        }, ensure_ascii=False))
    else:
        print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
