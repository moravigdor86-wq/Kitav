# Kitav Lab — public CI baseline

This repository contains the Kitav handwriting line-segmentation research lab, OCR adapters, model metadata, and synthetic regression tests.

## Privacy boundary

The public repository intentionally excludes personal letters, OCR transcripts, run outputs, local workspaces, caches, and model binaries. GitHub Actions uses synthetic test pages only. User documents are processed locally and must not be committed to this repository.

## Run tests

Local tests support 64-bit Python 3.13 or 3.14:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-ci.txt
python -m pytest -q
python -m compileall -q .
```

GitHub Actions runs the synthetic suite on Ubuntu and Windows. WSL shell scripts are syntax-checked on Ubuntu. A separate HeOCR 0.4.23 runtime job on Python 3.14 (Ubuntu and Windows) also loads and executes the bundled handwriting line reader on an invented synthetic line image. This verifies model/runtime compatibility only; it does not measure handwriting accuracy or process user documents.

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
- HeOCR 0.4.23 runs in its own Windows Python 3.13 64-bit environment (`.venv-heocr`), independently of the base lab environment. The installer checks the interpreter version and performs a local synthetic-line ONNX inference check before downloading the optional page segmenter. It does not overwrite an existing HeOCR environment created with another Python version. The stage-one report stores total, page, segmentation, and per-line runtimes plus raw confidence metadata when the engine exposes it; these values are diagnostic and are not calibrated accuracy probabilities. The stage-one runner independently refuses to start unless its interpreter is Python 3.13 64-bit.
- The legacy HeOCR R4D adapter remains isolated on Kraken 7.0.2 because its heocr-engine integration is pinned to that API. Do not upgrade this environment in place.
- The separate public Kraken 7.3 track installs into ~/.venvs/kitav-kraken-7_3, downloads the version-pinned PP-OCRv6 medium model, and smoke-tests the package BLLA v2 model. On Windows, run scripts/install_kraken_7_3_wsl.ps1 from PowerShell; from WSL, run bash scripts/install_kraken_7_3_wsl.sh /path/to/Kitav. Results are written locally under results/kraken_7_3_smoke/.
- BLLA v2 was not trained on Hebrew; its smoke test verifies inference execution, not Hebrew line-segmentation quality. PP-OCRv6 includes Hebrew training data, but its published Hebrew scores are in-domain random-split results and are not KITAV accuracy measurements.
- The standard `lab.py run --image ...` flow now detects `kraken_7_3_status.json` and, when the isolated environment is installed, sends the exact KITAV hybrid line crops to the separate PP-OCRv6 medium worker. It stores per-line text, blank/error status, crop hashes, and runtimes under `results/<run>/kraken73/`.
- Kraken 7.3 remains an optional research reader only. It is deliberately excluded from `auto_router` and cannot become the default without the same-source, human-verified CER/WER comparison. It does not run BLLA on the Hebrew page.
- Private/unpublished R4d/A1/R3h weights are explicitly not downloadable from archived DOI references.
- Public Kraken baseline metadata is documented in `kitav_engine/public_kraken_baselines.json`; no model weights are committed.

## Local evaluation on a real document

The lab includes an offline browser annotator at `kitav_engine/evaluation/annotate.html` (Windows launcher: `open_reference_annotator.bat`). The annotator supports zoom up to 4×, scrolling for dense pages, individual line deletion, reading-order reordering, and precise keyboard editing of selected boxes (arrow keys move; Alt+arrow adjusts edges; Delete removes; Escape deselects). Select the same source image used by `lab.py run`, draw one box per text line, and enter the human-verified transcript. To enable per-line CER/WER, enter one physical line per textarea line in matching reading order. The tool exports a local reference JSON with source SHA-256 and oriented image dimensions when supported.

Run:

```bash
python -m kitav_engine.evaluation.compare reference.json results/RUN_ID/results.json --output results/RUN_ID/evaluation.json
```

The command writes JSON metrics and a readable HTML dashboard. The report compares all available HeOCR and Tesseract readings, Kitav Local/Hybrid and R4d line geometry, and per-line OCR where complete geometry is available. Tesseract reads all detected lines by default. Explicitly capped runs are marked partial and excluded from full-coverage ranking. Missing crops are not treated as OCR failures; failed OCR reads with valid geometry are scored as empty text. Source SHA-256 and oriented dimensions are checked before line-coordinate evaluation.

Keep source images, reference JSON, transcripts, and run outputs local and out of the public repository.

## Multi-page evaluation

After producing one `evaluation.json` per human-verified page, combine them locally:

```bash
python -m kitav_engine.evaluation.aggregate results/page1/evaluation.json results/page2/evaluation.json --output results/aggregate.json
```

This writes JSON and HTML aggregate reports. CER/WER use micro-averaging (total edits divided by total reference units); line F1 is recomputed from summed TP/FP/FN using only pages where the segmentation run completed fully; pairwise reading-order concordance is aggregated separately from line detection. Partial segmentation pages remain visible in coverage counts but are excluded from aggregate line F1 and rankings. Only pages explicitly marked `human_verified: true` whose source image SHA-256 was computed locally and matches the lab run contribute to aggregate metrics. Pages without a computed source match are listed but excluded. The same source image cannot be counted twice. Engine versions and relevant model SHA-256 fingerprints are stored with the comparison; the aggregate separates different engine/model configurations instead of combining them. A configuration receives a ranking only when it has complete coverage across all eligible pages. The aggregate contains no transcripts. On Windows, `השוואת_תוצאות.bat` starts a per-document comparison and `איחוד_תוצאות.bat` combines page reports.

## Hebrew handwriting benchmark

The repository includes a local runner for the gated ivrit.ai Hebrew handwriting benchmark. Read [the dataset and rights notes](docs/HEBREW_HANDWRITING_DATASETS.md) first. The dataset requires the user to accept its access terms; CI never downloads it.

In the HeOCR environment, install the optional client and authenticate locally:

```powershell
.venv-heocr\Scripts\python.exe -m pip install datasets
hf auth login
.venv-heocr\Scripts\python.exe -m kitav_engine.evaluation.run_hebrew_handwriting_benchmark --config lines --split test
```

On Windows, double-click `בדיקת_כתב_יד_עברי.bat`; it runs the default full `lines` test and opens the HTML report. Add command-line arguments to the batch file (for example `--config pages`) to choose another config. Use `--max-samples 10 --fast` for a short smoke run. The full run uses all model width scales. The report stores metrics and sample indices only, not images or transcripts. It includes median and micro CER/WER plus multiset reference-word coverage. For benchmark-style comparison, the primary scores exclude blank/error reads and count them separately; an additional all-samples score penalizes every blank and failure. Higher word coverage is better; lower CER/WER is better. The `lines` config measures recognition on gold line crops; it does not measure line segmentation. The `pages` config also uses gold page boxes to crop the lines and still does not measure automatic segmentation. Full-page segmentation must be evaluated separately with the local reference annotator and KITAV comparison workflow.

## Evaluation integrity

Synthetic regression tests validate segmentation geometry, API contracts, metadata, privacy, and failure handling. HeOCR/Kraken contract tests may use mocks. CER/WER/F1 on handwritten content require independently verified human transcripts and line annotations; synthetic CI results do not establish OCR accuracy.
