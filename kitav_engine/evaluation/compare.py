"""CLI for comparing a local OCR result with a human-verified reference JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .metrics import evaluate_document_payloads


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
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))

    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        target = args.output.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(encoded, encoding="utf-8")
        print(json.dumps({"report": str(target), "schema": result["schema"]}, ensure_ascii=False))
    else:
        print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
