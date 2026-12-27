# -*- coding: utf-8 -*-
"""Run the full HeOCR R4d + A1 + R3h geometry/recognition pipeline on POSIX.

This worker is intentionally Linux/WSL-only. It validates pinned model files,
uses heocr-engine's Python API (needed for learned Hebrew reading order), and
saves raw geometry separately from the R3h text so the latter is not mistaken
for a validated human-handwriting recognizer.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any


def load_model_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_models(model_dir: Path, manifest_path: Path) -> dict[str, dict[str, Any]]:
    manifest = load_model_manifest(manifest_path)
    verified: dict[str, dict[str, Any]] = {}
    for model in manifest["models"]:
        path = model_dir / model["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing model {model['id']}: {path}")
        size = path.stat().st_size
        if size != model["size_bytes"]:
            raise ValueError(f"Model {model['id']} size mismatch: {size} != {model['size_bytes']}")
        digest = sha256_file(path)
        if digest.lower() != model["sha256"].lower():
            raise ValueError(f"Model {model['id']} SHA-256 mismatch")
        verified[model["id"]] = {**model, "path": str(path.resolve()), "verified": True}
    return verified


def run_pipeline(image: Path, output_dir: Path, model_dir: Path,
                 manifest_path: Path, device: str = "cpu") -> dict[str, Any]:
    if sys.platform == "win32":
        raise RuntimeError("Kraken/heocr-engine pipeline requires Linux or WSL2; native Windows is not supported.")
    output_dir.mkdir(parents=True, exist_ok=True)
    models = verify_models(model_dir, manifest_path)
    executable = shutil.which("heocr-engine")
    if not executable:
        raise RuntimeError("heocr-engine is not installed in this WSL/Linux environment.")
    try:
        kraken_version = importlib.metadata.version("kraken")
    except Exception:
        kraken_version = "unknown"
    try:
        engine_version = importlib.metadata.version("heocr-engine")
    except Exception:
        engine_version = "unknown"

    prediction_path = output_dir / "prediction.json"
    geometry_path = output_dir / "geometry.json"
    if prediction_path.exists():
        prediction_path.unlink()
    if geometry_path.exists():
        geometry_path.unlink()

    cmd = [executable, "kraken", str(image.resolve()), str(prediction_path),
           "--api", "python",
           "--segmentation-model", models["r4d"]["path"],
           "--reading-order-model", models["a1"]["path"],
           "--reading-order-classes", "region",
           "--recognition-model", models["r3h"]["path"],
           "--geometry-output", str(geometry_path),
           "--device", device]
    completed = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=3600, check=False)
    (output_dir / "stdout.log").write_text(completed.stdout or "", encoding="utf-8")
    (output_dir / "stderr.log").write_text(completed.stderr or "", encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError((completed.stderr or completed.stdout or "heocr-engine returned a non-zero exit code")[-5000:])
    if not geometry_path.is_file():
        raise RuntimeError("heocr-engine completed but did not produce geometry.json")

    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    prediction = json.loads(prediction_path.read_text(encoding="utf-8")) if prediction_path.is_file() else None
    lines = geometry.get("lines", []) if isinstance(geometry, dict) else []
    record = {
        "status": "success", "engine": "HeOCR R4d + A1 + R3h",
        "kraken_version": kraken_version, "heocr_engine_version": engine_version,
        "model_files": models, "input": str(image.resolve()),
        "line_count": len(lines), "geometry": geometry,
        "prediction": prediction,
        "line_order": geometry.get("line_order") if isinstance(geometry, dict) else None,
        "recognition_scope_warning": (
            "R3h is a synthetic font/handwriting-style recognizer, not a validated human-cursive "
            "handwriting recognizer. Use its text as a diagnostic only. For real handwritten "
            "line crops, compare separately with the HeOCR 0.4.22 bundled handwriting reader."
        ),
        "command": cmd,
    }
    (output_dir / "worker_result.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = parser.parse_args()
    try:
        result = run_pipeline(Path(args.image), Path(args.output), Path(args.model_dir),
                              Path(args.manifest), args.device)
        print(json.dumps({"status": result["status"], "line_count": result["line_count"],
                          "kraken_version": result["kraken_version"]}, ensure_ascii=False))
        return 0
    except Exception as exc:
        Path(args.output).mkdir(parents=True, exist_ok=True)
        failure = {"status": "error", "reason": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc()}
        (Path(args.output) / "worker_result.json").write_text(
            json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(failure, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
