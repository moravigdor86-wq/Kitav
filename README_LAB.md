# Kitav Lab — public CI baseline

This repository contains the Kitav handwriting line-segmentation research lab, OCR adapters, model metadata, and synthetic regression tests.

## Privacy boundary

The public repository intentionally excludes personal letters, OCR transcripts, run outputs, local workspaces, caches, and model binaries. GitHub Actions uses synthetic test pages only. User documents are processed locally and must not be committed to this repository.

## Run tests

Requires 64-bit Python 3.13:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-ci.txt
python -m pytest -q
python -m compileall -q .
```

GitHub Actions runs the synthetic suite on Ubuntu and Windows. WSL shell scripts are syntax-checked on Ubuntu. CI does not download OCR weights or claim recognition accuracy.

The doctor command stores a local JSON environment report under `results/doctor/` by default. During HeOCR runs, Kitav tests Tesseract's TSV capability. If `configs/tsv` is absent, it builds and tests a local tessdata overlay under `models/` without modifying the system Tesseract installation. If TSV still cannot be verified, the report records the reason. Kitav's independent plain-text Tesseract path keeps text even when word-level TSV metadata fails.

## Run on a local document

After installing the lab and required OCR engines:

```bash
python lab.py doctor
# Optional: choose an explicit local path for the diagnostic report
python lab.py doctor --output "results/doctor_report.json"
python lab.py run --image "/path/to/local/document.png"
```

The image is copied into a local-only workspace. Do not upload personal samples or OCR reports to this public repository.

## Engine isolation

- Local Kitav segmentation lives under `kitav_engine/segmentation_lab`.
- HeOCR runs in its own Windows Python environment.
- Kraken runs in Linux/WSL2.
- Private/unpublished R4d/A1/R3h weights are explicitly not downloadable from archived DOI references.
- Public Kraken baseline metadata is documented in `kitav_engine/public_kraken_baselines.json`; no model weights are committed.

## Evaluation integrity

Synthetic regression tests validate segmentation geometry, API contracts, metadata, and failure handling. HeOCR/Kraken contract tests may use mocks. CER/WER/F1 are not reported without independently verified human transcripts and line annotations.
