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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare local OCR text and line boxes against human-verified reference data."
    )
    parser.add_argument("reference", type=Path, help="local JSON with verified text and optional line boxes")
    parser.add_argument("prediction", type=Path, help="local JSON exported by an OCR run")
    parser.add_argument("--output", type=Path, help="optional local path for the metrics report")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument(
        "--ignore-whitespace", action="store_true",
        help="remove whitespace for CER (WER always uses normalized word boundaries)",
    )
    args = parser.parse_args(argv)

    try:
        reference = _read_payload(args.reference)
        prediction = _read_payload(args.prediction)
        result = evaluate_document_payloads(
            reference, prediction,
            iou_threshold=args.iou_threshold,
            ignore_whitespace=args.ignore_whitespace,
        )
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
