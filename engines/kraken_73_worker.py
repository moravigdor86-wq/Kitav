#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Optional Kraken 7.3 PP-OCRv6 reader for KITAV's existing line crops.

The worker does not segment pages. It consumes a manifest of already-created
KITAV line crops so multiple recognizers can be compared on identical inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

EXPECTED_KRAKEN_VERSION = "7.3"
EXPECTED_MODEL_MD5 = "e3411a453ce3b9e9efae3f8631d85762"
MODEL_DOI = "10.5281/zenodo.21788410"


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_line_manifest(manifest_path: Path, root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Line manifest must be a JSON object.")
    lines = payload.get("lines")
    if not isinstance(lines, list) or not lines:
        raise ValueError("Line manifest must contain a non-empty 'lines' array.")

    source_sha256 = payload.get("source_sha256")
    if source_sha256 is not None and (
        not isinstance(source_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", source_sha256)
    ):
        raise ValueError("source_sha256 must be a 64-character hexadecimal SHA-256 value.")

    root = root.resolve()
    seen_indices: set[int] = set()
    normalized: list[dict[str, Any]] = []
    for row in lines:
        if not isinstance(row, dict):
            raise ValueError("Every line manifest entry must be an object.")
        try:
            index = int(row["index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Every line requires a positive integer index.") from exc
        if index < 1 or index in seen_indices:
            raise ValueError("Line indices must be unique positive integers.")
        seen_indices.add(index)

        crop_value = row.get("crop")
        if not isinstance(crop_value, str) or not crop_value.strip():
            raise ValueError(f"Line {index} has no crop path.")
        crop_path = (root / crop_value).resolve()
        if not crop_path.is_relative_to(root):
            raise ValueError(f"Line {index} crop path escapes the local KITAV root.")
        if not crop_path.is_file():
            raise FileNotFoundError(f"Line {index} crop does not exist: {crop_path}")

        bbox = row.get("bbox")
        if (
            not isinstance(bbox, list) or len(bbox) != 4
            or any(not isinstance(value, (int, float)) for value in bbox)
            or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]
        ):
            raise ValueError(f"Line {index} requires a valid [x0, y0, x1, y1] bbox.")

        normalized.append({
            "index": index,
            "crop_path": crop_path,
            "bbox": [float(value) for value in bbox],
        })

    normalized.sort(key=lambda item: item["index"])
    if [row["index"] for row in normalized] != list(range(1, len(normalized) + 1)):
        raise ValueError("Line indices must be contiguous and start at 1.")
    return payload, normalized


def find_model(explicit: str | None = None) -> Path:
    if explicit:
        candidate = Path(explicit).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"PP-OCRv6 medium model does not exist: {candidate}")
        return candidate

    from platformdirs import user_data_dir
    root = Path(user_data_dir("htrmopo")).expanduser()
    if root.is_dir():
        matches = sorted(
            (path for path in root.rglob("medium.safetensors") if path.is_file()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for candidate in matches:
            if file_digest(candidate, "md5").lower() == EXPECTED_MODEL_MD5:
                return candidate
    raise FileNotFoundError(
        "Pinned PP-OCRv6 medium is not in the Kraken model cache. "
        f"Install it with: kraken get {MODEL_DOI}"
    )


def run_line(
    executable: str,
    model_path: Path,
    crop_path: Path,
    output_path: Path,
    *,
    timeout: int = 240,
) -> tuple[str, float, str | None]:
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            [
                executable, "-i", str(crop_path), str(output_path),
                "ocr", "--no-segmentation", "-m", str(model_path), "--base-dir", "R",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except Exception as exc:
        return "", time.perf_counter() - started, f"{type(exc).__name__}: {exc}"

    elapsed = time.perf_counter() - started
    log_text = (completed.stdout or "") + "\n" + (completed.stderr or "")
    if completed.returncode != 0:
        return "", elapsed, log_text[-2500:] or f"Kraken exit code {completed.returncode}"
    if not output_path.is_file():
        return "", elapsed, "Kraken returned success but did not create its text output."
    return output_path.read_text(encoding="utf-8", errors="replace").strip(), elapsed, None


def run_worker(
    manifest_path: Path,
    output_dir: Path,
    *,
    root: Path | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    root = (root or Path(__file__).resolve().parent.parent).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest, lines = load_line_manifest(manifest_path, root)

    version = importlib.metadata.version("kraken")
    if version != EXPECTED_KRAKEN_VERSION:
        raise RuntimeError(f"Expected Kraken {EXPECTED_KRAKEN_VERSION}; found {version}.")

    model_path = find_model(model)
    model_md5 = file_digest(model_path, "md5").lower()
    if model_md5 != EXPECTED_MODEL_MD5:
        raise RuntimeError(
            f"PP-OCRv6 model MD5 mismatch: expected {EXPECTED_MODEL_MD5}, received {model_md5}."
        )
    model_sha256 = file_digest(model_path, "sha256")

    executable = shutil.which("kraken")
    if not executable:
        raise FileNotFoundError("Kraken 7.3 executable was not found in PATH.")

    reads: list[dict[str, Any]] = []
    for row in lines:
        index = row["index"]
        output_path = output_dir / f"line_{index:03d}.txt"
        text, elapsed, error = run_line(
            executable, model_path, row["crop_path"], output_path
        )
        reads.append({
            "index": index,
            "bbox": row["bbox"],
            "crop_sha256": file_digest(row["crop_path"], "sha256"),
            "text": text,
            "status": "error" if error else "success",
            "error": error,
            "blank": not bool(text.strip()),
            "runtime_seconds": round(elapsed, 3),
            "output_file": output_path.name if output_path.is_file() else None,
        })

    all_attempted = len(reads) == len(lines) and all(
        row["status"] in {"success", "error"} for row in reads
    )
    error_count = sum(row["status"] == "error" for row in reads)
    blank_count = sum(row["status"] == "success" and row["blank"] for row in reads)
    ordered_text = "\n".join(
        row["text"] if row["status"] == "success" else "" for row in reads
    )
    (output_dir / "line_text.txt").write_text(ordered_text, encoding="utf-8")

    result: dict[str, Any] = {
        "status": "success" if error_count == 0 else ("partial" if error_count < len(reads) else "error"),
        "engine": "Kraken 7.3 / PP-OCRv6 medium",
        "kraken_version": version,
        "model": "PP-OCRv6 medium",
        "model_doi": MODEL_DOI,
        "model_md5": model_md5,
        "model_sha256": model_sha256,
        "source_sha256": manifest.get("source_sha256"),
        "segmentation_engine": manifest.get("segmentation_engine"),
        "line_count_supplied": len(lines),
        "line_evaluation_complete": all_attempted,
        "line_read_success_count": len(reads) - error_count,
        "line_read_error_count": error_count,
        "blank_line_count": blank_count,
        "confidence_available": False,
        "confidence_note": "Kraken output did not expose a calibrated per-line correctness probability.",
        "recognition_scope_warning": (
            "This worker reads KITAV-provided line crops; it does not evaluate page segmentation. "
            "No OCR accuracy is asserted without a human-verified transcription."
        ),
        "text_from_line_crops": ordered_text,
        "line_reads": reads,
        "runtime_seconds": round(sum(row["runtime_seconds"] for row in reads), 3),
        "output_dir": str(output_dir.resolve()),
    }
    (output_dir / "worker_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    try:
        result = run_worker(args.manifest, args.output, root=args.root, model=args.model)
        print(json.dumps({
            "status": result["status"],
            "line_count_supplied": result["line_count_supplied"],
            "line_read_error_count": result["line_read_error_count"],
            "blank_line_count": result["blank_line_count"],
            "model_md5": result["model_md5"],
        }, ensure_ascii=False))
        return 0 if result["status"] in {"success", "partial"} else 1
    except Exception as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        failure = {
            "status": "error",
            "engine": "Kraken 7.3 / PP-OCRv6 medium",
            "reason": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        (args.output / "worker_result.json").write_text(
            json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(failure, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
