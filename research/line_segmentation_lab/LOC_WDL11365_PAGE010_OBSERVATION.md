# REG-01 observation: LOC WDL 11365, page 10

Status: `RESEARCH_OBSERVATION` — not human-verified ground truth and not product acceptance.

## Source

- Library of Congress / World Digital Library: [Torah with Haftarah Selections](https://www.loc.gov/item/2021667536/)
- Resource: [gdcwdl.wdl_11365](https://www.loc.gov/resource/gdcwdl.wdl_11365/)
- Page sequence: 10; image identifier: `988478_0010`
- Catalog description: Yemenite square Hebrew script; two columns; 25 lines per column; dated 1485.
- Diagnostic image: official LOC IIIF 25% derivative, 927 × 1097 px.
- SHA-256 of the downloaded derivative: `fa76e3d01d8dbf0a3da3c45dab49d467384627fb2f9d3d1dd3d4b13dc4a14e50`
- The scan itself is not committed to the repository. The preview and overlay are retained only as a short-lived Actions artifact for inspection.

## Observed result

REG-01 returned:

- `single_column`
- reason: `no_sustained_internal_gutter`
- candidate count: 0
- Otsu threshold: 75
- analysis mask SHA-256 before/after: identical
- ink pixels: 191,587 in / 191,587 assigned

Visual inspection shows two body-text columns. A first-pass manual proposal places their body boxes at:

- right column, read order 1: `[442, 111, 723, 920]`
- left column, read order 2: `[118, 108, 397, 907]`
- central gap: `[397, 108, 442, 920]`

These coordinates are an assistant proposal only. They require human review before they can be used as ground truth.

## Why the review fallback missed it

At the detector's 25% working scale, the central low-occupancy corridor is about 46 px wide (roughly 5% of page width). It has dispersed marks in six of 24 vertical bins, 75% blank-bin ratio, ink ratio about 2.9%, full side coverage, and aligned rows.

The strict split criteria were not met, as intended. However, the review-only fallback also skipped the corridor because its minimum review width was 6% of page width.

## Change and safety boundary

The fallback minimum was reduced from 6% to 4% of page width, while retaining the separate (2 \times) minimum-gutter floor and all evidence checks. The fallback can only emit `needs_review`; it cannot create a strong candidate or split the page automatically.

A synthetic regression proxy exercises a 54 px annotated corridor at 5% page width. The public LOC scan remains outside the committed test suite. Re-run the official-source diagnostic after the change to confirm that it is now flagged for review.

## Rights and distribution

The official LOC World Digital Library record presents the digitized material for reuse, but the source record also identifies the National Library of Israel as holding the manuscript. The item's precise reuse conditions have not been confirmed independently with the originating collection. Therefore no image or derivative is committed to the repository or redistributed as a permanent test fixture.
