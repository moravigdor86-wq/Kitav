# -*- coding: utf-8 -*-
"""Run pinned HeOCR on the exact line crops from a KITAV Tesseract baseline.

This script does not re-segment, resize, normalize, deskew, or clean any crop.
It verifies every crop SHA-256 against the original run manifest and preserves
raw HeOCR text and per-line JSON. One engine is used in this run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from heocr_worker import _document_record, _hash, inspect_heocr_models  # noqa: E402

EXPECTED_VERSION = "0.4.23"


def read_manifest(path: Path, crops_dir: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 58:
        raise ValueError(f"Expected exactly 58 baseline rows; found {len(rows)}")
    seen: set[str] = set()
    for row in rows:
        rel = row["crop_file"].replace("\\", "/")
        name = Path(rel).name
        if name in seen:
            raise ValueError(f"Duplicate crop filename in manifest: {name}")
        seen.add(name)
        crop = crops_dir / name
        if not crop.is_file():
            raise FileNotFoundError(f"Missing baseline crop: {crop}")
        actual = _hash(crop)
        expected = row["sha256_crop"].strip().lower()
        if actual != expected:
            raise ValueError(f"Crop SHA-256 mismatch for {name}: {actual} != {expected}")
        with Image.open(crop) as im:
            im.verify()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="HeOCR 0.4.23 on the exact 58 Halper 438 baseline crops")
    parser.add_argument("--manifest", required=True, help="Tesseract baseline run_manifest.csv")
    parser.add_argument("--crops", required=True, help="Tesseract baseline line_crops directory")
    parser.add_argument("--output", required=True, help="New, empty output directory")
    parser.add_argument("--engine-root", required=True, help="KITAV kitav_engine directory")
    args = parser.parse_args()

    manifest = Path(args.manifest).resolve()
    crops_dir = Path(args.crops).resolve()
    output = Path(args.output).resolve()
    engine_root = Path(args.engine_root).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    version = importlib.metadata.version("heocr")
    if version != EXPECTED_VERSION:
        raise RuntimeError(f"Expected HeOCR {EXPECTED_VERSION}; found {version}")

    os.environ["HEOCR_NO_UPDATE_CHECK"] = "1"
    os.environ["HEOCR_MODELS"] = str(engine_root.parent / "models" / "heocr-cache")
    os.environ["HF_HUB_OFFLINE"] = "1"

    rows = read_manifest(manifest, crops_dir)
    models = inspect_heocr_models()
    if models.get("status") == "unavailable":
        raise RuntimeError(f"HeOCR model inventory unavailable: {models}")
    line_reader_ready = bool(models.get("line_reader_ready"))
    if not line_reader_ready:
        raise RuntimeError("Pinned HeOCR handwriting line-reader weights are not verified; refusing to silently benchmark the ordinary OCR fallback.")

    import heocr

    options = {
        "ocr_lang": "heb",
        "handwriting_lines": True,
        "handwriting_auto_page": False,
        "handwriting_auto_line": line_reader_ready,
        "crnn_word_confidence": False,
    }

    records: list[dict[str, Any]] = []
    raw_dir = output / "raw_text"
    json_dir = output / "line_json"
    raw_dir.mkdir()
    json_dir.mkdir()
    started = time.perf_counter()

    for index, source_row in enumerate(rows, 1):
        crop_name = Path(source_row["crop_file"].replace("\\", "/")).name
        crop_path = crops_dir / crop_name
        line_key = f'{source_row["folio"]}_{source_row["line_id"]}'
        line_started = time.perf_counter()
        record: dict[str, Any] = {
            "folio": source_row["folio"],
            "line_id": source_row["line_id"],
            "reading_order": int(source_row["reading_order"]),
            "semantic_role": source_row.get("semantic_role", ""),
            "crop_file": crop_name,
            "crop_sha256": _hash(crop_path),
            "status": "success",
        }
        try:
            doc = heocr.extract(str(crop_path), **options)
            payload = _document_record(doc)
            record.update(payload)
            (raw_dir / f"{line_key}.txt").write_text(payload["text"], encoding="utf-8")
            (json_dir / f"{line_key}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            record.update({"status": "error", "error": f"{type(exc).__name__}: {exc}", "text": ""})
            (raw_dir / f"{line_key}.txt").write_text("", encoding="utf-8")
            (json_dir / f"{line_key}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        record["runtime_seconds"] = round(time.perf_counter() - line_started, 6)
        records.append(record)
        print(f"[{index:02d}/58] {line_key}: {record['status']} ({record.get('char_count', 0)} chars)")

    fields = [
        "folio", "line_id", "reading_order", "semantic_role", "crop_file", "crop_sha256",
        "status", "char_count", "word_count", "runtime_seconds", "error",
    ]
    with (output / "run_manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    report = {
        "engine": "HeOCR",
        "version": version,
        "language": "heb",
        "mode": "one human-reviewed line crop per call",
        "call_options": options,
        "model_inventory": models,
        "source_manifest": str(manifest),
        "crop_count": len(rows),
        "successful_calls": sum(x["status"] == "success" for x in records),
        "failed_calls": sum(x["status"] != "success" for x in records),
        "blank_successful_reads": sum(x["status"] == "success" and not x.get("text", "").strip() for x in records),
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "source_crop_hashes_verified": True,
        "raw_output_preserved": True,
        "cer": None,
        "wer": None,
        "accuracy_note": "No human-verified transcription was supplied; CER/WER are not calculated.",
        "postprocessing": "None. OCR text is saved as returned by HeOCR.",
    }
    (output / "REPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "REPORT.md").write_text(
        "# KITAV — HeOCR line-crop run\n\n"
        f"- HeOCR: {version}\n- Input crops: {len(rows)}\n"
        f"- Successful calls: {report['successful_calls']}\n"
        f"- Failed calls: {report['failed_calls']}\n"
        f"- Blank successful reads: {report['blank_successful_reads']}\n"
        f"- Handwriting line reader verified: {line_reader_ready}\n"
        "- CER/WER: not calculated (no human-verified transcription).\n"
        "- Original crop bytes verified against Tesseract baseline manifest; no image or text cleanup.\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["failed_calls"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
