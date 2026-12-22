# -*- coding: utf-8 -*-
"""Local Kitav model-integrity inventory. Does not download model weights."""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "kitav_engine"
RESULTS = ROOT / "results"
TESSDATA_SHA256 = "11f9e43ab227f786352a50f75c94c2e9906f1baba86d93276da19da7ce0904db"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def module_info(module: str, distribution: str | None = None) -> dict:
    try:
        if importlib.util.find_spec(module) is None:
            return {"installed": False}
        try:
            version = importlib.metadata.version(distribution or module.replace("_", "-"))
        except importlib.metadata.PackageNotFoundError:
            version = None
        return {"installed": True, "version": version}
    except Exception as exc:
        return {"installed": False, "error": f"{type(exc).__name__}: {exc}"}


def check_tesseract() -> dict:
    exe = shutil.which("tesseract")
    if not exe:
        return {"available": False, "status": "not_installed"}
    try:
        version = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10)
        langs = subprocess.run([exe, "--list-langs"], capture_output=True, text=True, timeout=15)
        lang_text = (langs.stdout or "") + "\n" + (langs.stderr or "")
        hebrew = any(x.strip().lower() in {"heb", "hebrew"} for x in lang_text.splitlines())
        return {
            "available": version.returncode == 0,
            "path": exe,
            "version": (version.stdout or version.stderr).splitlines()[0],
            "hebrew_listed": hebrew,
            "status": "ready" if version.returncode == 0 and hebrew else "incomplete",
        }
    except Exception as exc:
        return {"available": False, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def check_manifest(filename: str, private: bool) -> dict:
    path = ENGINE / filename
    if not path.is_file():
        return {"manifest": filename, "status": "missing"}
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for item in data.get("models", []):
        model_path = ROOT / "models" / "r4d" / item.get("filename", "")
        present = model_path.is_file()
        digest = sha256_file(model_path) if present else None
        expected = item.get("sha256")
        rows.append({
            "id": item.get("id"),
            "license": item.get("license"),
            "publication_status": item.get("publication_status"),
            "weight_access": item.get("weight_access"),
            "local_file_present": present,
            "sha256_matches": bool(present and expected and digest == expected),
            "status": "verified" if present and expected and digest == expected else
                      ("local_file_mismatch" if present else
                       ("unpublished_private_weights_not_available" if private else "public_model_not_downloaded")),
        })
    return {"manifest": filename, "models": rows}


def main() -> int:
    data = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "modules": {
            name: module_info(name, dist)
            for name, dist in [
                ("PIL", "Pillow"), ("numpy", "numpy"), ("cv2", "opencv-python"),
                ("scipy", "scipy"), ("heocr", "heocr"), ("kraken", "kraken"),
                ("onnxruntime", "onnxruntime"),
            ]
        },
        "tesseract": check_tesseract(),
        "archival_models": check_manifest("archival_models.json", private=True),
        "public_kraken_models": check_manifest("public_kraken_baselines.json", private=False),
        "reference_checks": {
            "tesseract_hebrew_reference_sha256": TESSDATA_SHA256,
            "model_weights_bundled": False,
            "private_documents_bundled": False,
        },
        "limits": [
            "Model availability is not evidence of recognition accuracy.",
            "CER/WER require an independently verified human transcription.",
            "Tesseract confidence is not an accuracy percentage.",
        ],
    }
    out = RESULTS / "model_integrity"
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "model_integrity_report.json"
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(json_path), "modules": data["modules"],
                      "tesseract": data["tesseract"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
