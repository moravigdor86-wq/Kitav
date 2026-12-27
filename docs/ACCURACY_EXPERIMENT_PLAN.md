# KITAV accuracy research and controlled experiment plan

Status: design and code audit, 2026-12-23
Target branch: ci/bootstrap
Current baseline: Kitav 0.4.14 / HeOCR 0.4.23

## Executive summary

KITAV already has a paired Apache-vs-NC benchmark runner. In `--reader both` mode it materializes the dataset rows once, evaluates both readers against the same reference examples, verifies matching sample keys, and writes aggregate and per-line comparisons without writing source images or transcripts to the report.

The next accuracy work should be experimental, not an immediate model replacement. The current gated test set is small (225 line crops / 10 writers according to its dataset documentation) and must remain held out. Do not tune preprocessing, language priors, decoding settings, or thresholds against this test set and then report the same set as independent evidence.

## Public Kraken 7.3 candidate track

The public Kraken path is deliberately separate from the legacy HeOCR R4D adapter.

- Runtime: kraken==7.3 in a dedicated WSL2 environment at ~/.venvs/kitav-kraken-7_3. Do not change the legacy kitav-r4d environment, which remains pinned to Kraken 7.0.2 for its heocr-engine integration.
- Layout candidate: BLLA v2, the default model packaged with Kraken 7.3, verified against the published model-file MD5. Its documented training corpus contains Latin, Arabic, and Greek scripts, not Hebrew. It is therefore a layout candidate to measure, not a Hebrew-capable default by assumption.
- Recognition candidate: the version-pinned PP-OCRv6 medium model (Zenodo version DOI 10.5281/zenodo.21788410), verified against its published MD5 and loaded through Kraken 7.3. The model card lists Hebrew among its 44 languages and reports Hebrew CER/WER of 5.06%/14.21% on 3,426 lines. The test split is random within documents rather than document-disjoint; treat those scores as in-domain model-card results, not independent evidence for KITAV or for the 1964 letter.
- The synthetic runtime check only proves that BLLA and PP-OCRv6 load and execute. No synthetic output may be reported as real handwriting accuracy. The user document remains local and will be evaluated only after a human-verified reference is available.

The two model roles must be measured separately: BLLA line geometry (precision/recall/F1, missed/split/merged lines and reading order) and PP-OCRv6 recognition on identical human-verified line crops (CER/WER, including blank/error penalties).

## Code audit: verified in the current branch

### Existing strengths
- `kitav_engine/evaluation/run_hebrew_handwriting_benchmark.py` supports Apache, NC, and paired `both` modes.
- Paired mode evaluates the same materialized rows and checks that the sample-index/line-index keys match.
- Reports include CER, WER, multiset word coverage, blank outputs, read errors, crop/data errors, and per-line wins/ties.
- The report deliberately excludes images, gold text, OCR text, writer demographics, contributor identifiers, and external record identifiers.
- Fast mode is explicitly recorded and changes the reader's scale/TTA count; it must not be mixed with full-run results.
- The runner pins HeOCR 0.4.23 and records model identity, licence, and hashes.
- The line benchmark is explicitly scoped to recognition on reference crops. It does not evaluate automatic page segmentation.
- `kitav_engine/auto_router.py` documents its score as a heuristic ranking aid, not calibrated probability or OCR accuracy.
- The page segmentation pipeline in `kitav_engine/handwriting_page.py` uses a separate segmentation mask and sends crops from the original deskewed image to recognition. This separation should be preserved: removing notebook rules from the recognizer's source crop could erase handwriting.

### Important limitations
- Dataset size and writer count are limited; line-level counts are not independent writer-level evidence.
- A lower median CER can hide failures on a subset of writers or difficult page conditions.
- Confidence values are not calibrated correctness probabilities.
- A recognizer tested on gold/reference crops has not been tested on KITAV's automatic line detection, crop boundaries, or reading order.
- A post-correction language model can make plausible but false substitutions, especially for names, abbreviations, rare words, and source-specific terminology.
- Apache and NC are related runtime/model-family options; agreement between them is not independent proof of correctness.

## Accuracy measurement contract

Every experiment must record:
- dataset id, config, split, and access/licence revision where available;
- exact engine/package version, reader and segmentation model identifiers, model hashes, and licences;
- preprocessing variant and all parameter values;
- reader settings (including scale/TTA count), runtime versions, and device/provider;
- sample count, successful reads, blank outputs, read exceptions, and preparation failures;
- micro CER/WER and per-line median CER/WER;
- word coverage, both including failed/blank reads and separately on successful reads;
- paired per-line deltas and counts of wins/ties/losses;
- writer-level aggregates where the dataset schema permits it, without emitting writer identities into public reports.

Never call CER/WER an accuracy percentage. Lower error rates are better. Higher word coverage is better. Always show blank/error counts and all-sample metrics beside successful-read-only metrics.

For uncertainty, prefer paired bootstrap resampling clustered by writer (not independent resampling of individual lines). With only ten writers, confidence intervals will be wide; state this limitation. Do not rank variants based on tiny differences that are within uncertainty.

## Experiment sequence

### E0 — Reproduce the baseline
Run full `--reader both --config lines --split test` with no `--fast`. Save the report and environment details. This is the reference run, not a tuning run.

### E1 — Input image variants (one factor at a time)
Evaluate each variant against the same line crops and same readers:
1. original RGB (control);
2. grayscale conversion;
3. conservative contrast/autocontrast;
4. mild sharpening;
5. conservative contrast + mild sharpening.

Do not initially add thresholding, morphology, aggressive denoising, or background removal. These can erase dots, thin strokes, and small diacritics. Keep original pixels untouched and make every variant opt-in. A transform only becomes a default if it improves paired results across writers and does not materially increase blank/error rates.

### E2 — Geometry and crop robustness
Use the page config and separately verified page crops to test:
- small padding around each gold line box;
- padding sensitivity (e.g. 0%, 2%, 4%, 6% of crop height);
- mild deskew only when skew is measured and exceeds a conservative threshold;
- crop clipping and neighboring-line contamination.

Keep this separate from E1. Do not infer segmentation quality from gold line boxes.

### E3 — Decoder and model settings
Inspect the installed HeOCR 0.4.23 public API before changing decoder parameters. Record current defaults first. Test one setting at a time:
- scale/TTA views;
- beam search / candidate count if exposed by the pinned API;
- language prior or lexicon if exposed and licensed.

Do not assume these options exist in the pinned Apache or NC reader just because another project exposes them. Avoid monkey-patching private internals for a production default. Any exploratory private-API experiment must be isolated, version-pinned, and marked experimental.

### E4 — Ensemble / arbitration
Only after E0-E3, test:
- exact agreement regions;
- character-level sequence alignment;
- confidence-weighted arbitration only if confidence is calibrated on a separate development set;
- disagreement-triggered human review.

Do not use KITAV's current heuristic route score as a correctness probability. Do not automatically replace rare Hebrew words with common dictionary words.

### E5 — Full-page pipeline
Evaluate line detection, crop completeness, line ordering, and recognition as separate metrics. Build a manually verified page reference set that is separate from the gated line-crop test set. Report:
- line detection precision/recall/F1 (and box IoU threshold);
- missed, split, merged, and extra lines;
- reading-order accuracy;
- OCR CER/WER on matched lines;
- end-to-end page CER/WER including missed lines.

## Recommended error taxonomy

For a human-reviewed development set, classify errors without changing the source transcript:
- glyph confusion (visually similar letters);
- final-form confusion;
- missing/extra diacritic or dot;
- word boundary / spacing;
- merged or split word;
- line crop clipped;
- neighboring-line contamination;
- skew / perspective / curved baseline;
- faint ink / bleed-through / low resolution;
- rare word, name, abbreviation, or domain vocabulary;
- blank output / runtime failure.

This taxonomy will tell us whether to improve the recognizer, image preparation, segmentation, or language-aware review.

## Data governance and leakage prevention

- Keep the gated test set untouched. Do not tune against it.
- Use a separate development set for selecting transforms and decoder settings.
- Keep all dataset images, OCR text, gold transcripts, caches, and private annotations local.
- Public reports should contain metrics and anonymous sample positions only.
- Do not add model weights or benchmark assets to the public repository or CI.
- Verify licences before any commercial use; the NC reader's CC-BY-NC-SA-4.0 terms are non-commercial.
- Any user correction memory must be opt-in, local by default, and separated from benchmark evaluation. Do not train on unverified corrections.

## Go/no-go criteria for a proposed default

A candidate change is eligible for default only when:
1. it is reproducible with exact versions and settings;
2. it improves paired all-sample micro CER and/or WER on a development set;
3. it does not materially worsen blank/error rates or writer-level results;
4. its benefit persists across more than one writer and more than one document condition;
5. it does not create unacceptable regressions for names/rare terms;
6. it passes the existing Ubuntu/Windows CI suite;
7. its licence and runtime cost are acceptable.

If evidence is inconclusive, keep the option available but do not make it the default.

## Immediate next implementation tasks

1. Add a separate local development-set experiment runner for controlled image variants; never add variants to the public benchmark default implicitly.
2. Add writer-clustered paired bootstrap summaries to reports, using anonymous writer grouping internally and excluding identities from outputs.
3. Add an annotation workflow for the error taxonomy and crop-quality labels.
4. Add a separate page-level reference evaluation protocol for segmentation and end-to-end recognition.
5. Only then investigate decoder controls exposed by the pinned HeOCR API.

## Current conclusion

The highest-value next step is a reproducible, controlled development-set experiment runner. Do not switch KITAV's default OCR reader or add automatic language correction until the paired measurements support that decision.
