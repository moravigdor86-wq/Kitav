# Halper 438 — Tesseract line-crop baseline

Date: 2026-12-27

## Scope

A single-engine baseline was run on the human-reviewed line geometry for OPenn Halper 438, folios 1r and 1v. The original source scans were not modified. Each annotated box was cropped directly from its source image and passed to one OCR engine, one line at a time.

## Reproducibility

- Engine: Tesseract 5.5.0
- Language: `heb`
- Page segmentation mode: `--psm 7`
- Command: `tesseract <line_crop.png> stdout -l heb --psm 7`
- Source folio 1r SHA-256: `4db84acd1936dce9062632ee6dda70ea8c77ab04036a6e0795660b96ad5e6355`
- Source folio 1v SHA-256: `4840a8020c68e74083ec539a17b5ea8bbc8d10fb76f363ae976f7d877ae54945`
- Hebrew traineddata SHA-256: `11f9e43ab227f786352a50f75c94c2e9906f1baba86d93276da19da7ce0904db`

## Results

| Folio | Human-reviewed boxes | Non-empty OCR outputs | Empty outputs |
|---|---:|---:|---:|
| 1r | 28 | 28 | 0 |
| 1v | 30 (29 body lines + 1 chapter heading) | 29 | 1 |
| **Total** | **58** | **57** | **1** |

All 58 Tesseract invocations exited with code 0. A successful process exit does not imply correct recognition.

Visual inspection of the raw Hebrew output indicates that most body-line readings are substantially corrupted/unreadable. The isolated chapter heading was recognized as `פרק 1`. One narrow line box on folio 1v (L29) returned empty text.

## Evaluation limits

- CER and WER are **not calculated**: the supplied reference contains human-reviewed geometry and structural labels, but no human-verified transcription.
- This is a baseline only. It does not establish that Tesseract is suitable for this manuscript.
- No denoising, binarization, deskewing, normalization, text correction, or post-processing was applied to the line crops or OCR output.
- The source is a historical Sephardic semi-cursive/semi-square manuscript. Results should not be generalized to modern handwritten Hebrew.

## Protocol

The run follows the project comparison rules: same source images, one OCR engine in this run, original raw output retained, and no cleanup of OCR text. The full local run package contains line crops, raw stdout/stderr per line, a CSV manifest, and the machine-readable report. No manuscript images, crops, or OCR outputs are committed to this repository.
