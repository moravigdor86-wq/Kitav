# Changelog 0.3.6
- Integrated two-column, four-row synthetic page with word gaps, detached marks, non-text rules and diagonal inter-row bridge.
- Persistent vertical-gutter detector rejects broad word gaps and survives one isolated dot in the gutter.
- Full page is used for segmentation and residual analysis.
- Word-fragment bridge produces four row groups with zero cross-row mixed groups; 54/56 anchors mapped.
- Detached marks: 12 assigned, one ambiguous, zero deleted.
- One connected component crossing two row hypotheses is flagged for review even when residual-only bridge detection has no pixels left.
- 47/47 tests pass from a clean extracted ZIP.
- No OCR, no CER/WER, synthetic only, product code unchanged.
