"""Portable local Kitav model inventory; does not download model weights."""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TESSDATA_SHA256 = "11f9e43ab227f786352a50f75c94c2e9906f1baba86d93276da19da7ce0904db"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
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


def tesseract_info() -> dict:
    exe = shutil.which("tesseract")
    if not exe:
        return {"available": False, "status": "not_installed"}
    try:
        ver = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10)
        langs = subprocess.run([exe, "--list-langs"], capture_output=True, text=True, timeout=15)
        text = (langs.stdout or "") + "\\n" + (langs.stderr or "")
        heb = any(line.strip().lower() in {"heb", "hebrew"} for line in text.splitlines())
        return {"available": ver.returncode == 0, "version": (ver.stdout or ver.stderr).splitlines()[0],
                "hebrew_listed": heb, "status": "ready" if ver.returncode == 0 and heb else "incomplete"}
    except Exception as exc:
        return {"available": False, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def manifest_info(filename: str) -> dict:
    path = ROOT / "kitav_engine" / filename
    if not path.is_file():
        return {"manifest": filename, "status": "missing"}
    data = json.loads(path.read_text(encoding="utf-8"))
    models = []
    for model in data.get("models", []):
        local = ROOT / "models" / "r4d" / model.get("filename", "")
        present = local.is_file()
        digest = sha256_file(local) if present else None
        verified = bool(present and model.get("sha256") == digest)
        models.append({
            "id": model.get("id"), "license": model.get("license"),
            "publication_status": model.get("publication_status"),
            "local_file_present": present, "sha256_verified": verified,
            "status": "verified" if verified else ("mismatch" if present else "not_downloaded_or_unpublished"),
        })
    return {"manifest": filename, "models": models}


def main() -> int:
    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "modules": {
            name: module_info(name, dist)
            for name, dist in [
                ("PIL", "Pillow"), ("numpy", "numpy"), ("cv2", "opencv-python"),
                ("heocr", "heocr"), ("kraken", "kraken"), ("onnxruntime", "onnxruntime"),
            ]
        },
        "tesseract": tesseract_info(),
        "archival_models": manifest_info("archival_models.json"),
        "public_kraken_models": manifest_info("public_kraken_baselines.json"),
        "reference": {
            "tesseract_hebrew_sha256": TESSDATA_SHA256,
            "private_documents_included": False,
            "model_weights_included": False,
        },
        "limits": [
            "No CER/WER without independently verified ground-truth transcription.",
            "Tesseract confidence is not an accuracy percentage.",
        ],
    }
    output = ROOT / "results" / "model_integrity" / "model_integrity_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(output), "tesseract": report["tesseract"],
                      "modules": report["modules"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
