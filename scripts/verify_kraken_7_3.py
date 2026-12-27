#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime-only smoke test for Kraken 7.3, bundled BLLA v2, and PP-OCRv6 medium."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import importlib.resources
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
from PIL import Image, ImageDraw, ImageFont
from platformdirs import user_data_dir

KRAKEN_VERSION = "7.3"
BLLA_MD5 = "f3d933d00dba8b47bbc2f11804cd32f0"
PPOCR_MEDIUM_MD5 = "e3411a453ce3b9e9efae3f8631d85762"
PPOCR_MODEL_DOI = "10.5281/zenodo.21788410"


def digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_medium_model(explicit: str | None) -> Path:
    if explicit:
        candidate = Path(explicit).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"PP-OCRv6 model file does not exist: {candidate}")
    root = Path(user_data_dir("htrmopo")).expanduser()
    if root.is_dir():
        matches = sorted(
            (p for p in root.rglob("medium.safetensors") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for candidate in matches:
            if digest(candidate, "md5").lower() == PPOCR_MEDIUM_MD5:
                return candidate
    raise FileNotFoundError(
        "PP-OCRv6 medium.safetensors was not found in the htrmopo model cache. "
        f"Download it with: kraken get {PPOCR_MODEL_DOI}"
    )


def pick_font() -> ImageFont.ImageFont:
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansHebrew-Regular.ttf",
        "/mnt/c/Windows/Fonts/arial.ttf",
        "/mnt/c/Windows/Fonts/Arial.ttf",
    )
    for item in candidates:
        path = Path(item)
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), 46)
            except OSError:
                pass
    return ImageFont.load_default()


def create_test_images(output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    font = pick_font()
    # BLLA v2's corpus is Latin, Arabic, and Greek; use Latin to test execution.
    page = Image.new("RGB", (1900, 1450), "white")
    draw = ImageDraw.Draw(page)
    layout_lines = [
        "KITAV layout smoke test",
        "A document contains several independent text lines.",
        "The page segmentation model should return baseline regions.",
        "This synthetic sample verifies runtime execution only.",
        "It is not a real Hebrew handwriting accuracy test.",
        "Keep text, spacing, and margins simple for this smoke test.",
        "The model output is stored only as a local diagnostic artifact.",
        "A separate human reference is required for accuracy evaluation.",
        "The final result must be measured on identical source documents.",
    ]
    y = 100
    for line in layout_lines:
        draw.text((120, y), line, font=font, fill="black")
        y += 135
    page_path = output_dir / "synthetic_layout_page.png"
    page.save(page_path)

    hebrew_line = Image.new("RGB", (1800, 180), "white")
    ImageDraw.Draw(hebrew_line).text(
        (80, 55), "שלום עולם בדיקת זיהוי כתב עברי", font=font, fill="black"
    )
    line_path = output_dir / "synthetic_hebrew_line.png"
    hebrew_line.save(line_path)
    return page_path, line_path


def run_command(command: list[str], timeout: int = 300) -> tuple[str, float]:
    started = time.perf_counter()
    result = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2"),
            "TOKENIZERS_PARALLELISM": "false",
        },
    )
    elapsed = time.perf_counter() - started
    if result.returncode:
        detail = (result.stdout + "\n" + result.stderr)[-5000:]
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {' '.join(command)}\n{detail}"
        )
    return result.stdout + "\n" + result.stderr, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/kraken_7_3_smoke")
    parser.add_argument("--recognizer-model", default=None)
    args = parser.parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    installed = importlib.metadata.version("kraken")
    if installed != KRAKEN_VERSION:
        raise RuntimeError(f"Expected kraken {KRAKEN_VERSION}, found {installed}")

    blla_path = Path(str(importlib.resources.files("kraken").joinpath("blla.mlmodel"))).resolve()
    if not blla_path.is_file():
        raise FileNotFoundError(f"Kraken package has no default BLLA model: {blla_path}")
    blla_md5 = digest(blla_path, "md5")
    if blla_md5.lower() != BLLA_MD5:
        raise RuntimeError(
            f"Packaged BLLA does not match published v2. Expected {BLLA_MD5}, got {blla_md5}."
        )

    medium_path = find_medium_model(args.recognizer_model)
    medium_md5 = digest(medium_path, "md5")
    if medium_md5.lower() != PPOCR_MEDIUM_MD5:
        raise RuntimeError(
            f"PP-OCRv6 checksum mismatch. Expected {PPOCR_MEDIUM_MD5}, got {medium_md5}."
        )
    medium_sha256 = digest(medium_path, "sha256")
    executable = shutil.which("kraken")
    if not executable:
        raise FileNotFoundError("The 'kraken' command was not found in PATH.")

    page_path, line_path = create_test_images(output_dir)
    segmentation_path = output_dir / "synthetic_layout.json"
    recognition_path = output_dir / "synthetic_hebrew_ocr.txt"
    _, blla_seconds = run_command([
        executable, "-i", str(page_path), str(segmentation_path), "segment", "-bl",
    ])
    if not segmentation_path.is_file():
        raise RuntimeError("BLLA did not write its segmentation JSON.")
    segmentation = json.loads(segmentation_path.read_text(encoding="utf-8"))
    detected_lines = segmentation.get("lines", [])
    if not isinstance(detected_lines, list) or not detected_lines:
        raise RuntimeError("BLLA returned no line regions on the synthetic layout page.")

    _, recognizer_seconds = run_command([
        executable, "-i", str(line_path), str(recognition_path),
        "ocr", "--no-segmentation", "-m", str(medium_path), "--base-dir", "R",
    ])
    if not recognition_path.is_file():
        raise RuntimeError("PP-OCRv6 did not write its output file.")
    predicted_text = recognition_path.read_text(encoding="utf-8", errors="replace")

    report: dict[str, Any] = {
        "status": "success",
        "test_kind": "runtime_and_synthetic_inference_smoke_only",
        "accuracy_claim": False,
        "kraken_version": installed,
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "blla": {
            "file": str(blla_path), "md5": blla_md5,
            "model_record": "https://doi.org/10.5281/zenodo.22879549",
            "inference_seconds": round(blla_seconds, 3),
            "synthetic_page_language": "Latin",
            "detected_lines": len(detected_lines),
            "hebrew_segmentation_not_proven": True,
        },
        "recognizer": {
            "name": "PP-OCRv6 medium",
            "model_record": f"https://doi.org/{PPOCR_MODEL_DOI}",
            "file": str(medium_path), "md5": medium_md5, "sha256": medium_sha256,
            "inference_seconds": round(recognizer_seconds, 3),
            "synthetic_input_language": "Hebrew",
            "output_character_count": len(predicted_text.strip()),
        },
        "generated_artifacts": {
            "layout_image": str(page_path), "layout_json": str(segmentation_path),
            "hebrew_line_image": str(line_path), "hebrew_ocr_output": str(recognition_path),
        },
        "limitations": [
            "Synthetic inference is a runtime smoke test, not a recognition accuracy benchmark.",
            "BLLA v2 training corpus contains Latin, Arabic, and Greek, not Hebrew.",
            "PP-OCRv6 Hebrew metrics are in-domain random-split results, not a KITAV measurement.",
            "Compare engines on identical independently transcribed local documents before changing defaults.",
        ],
    }
    report_path = output_dir / "kraken_7_3_smoke.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"SMOKE_REPORT={report_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
