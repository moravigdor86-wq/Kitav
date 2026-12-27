# OPenn Halper 438 — Hebrew manuscript diagnostic candidate

Status: `SELECTED_FOR_MULTI_PAGE_DIAGNOSTIC`; not a ground-truth fixture or product-accepted.

## Source and script

- Item: https://openn.library.upenn.edu/Data/0002/html/h438.html
- Title: *Pardes rimonim*, section 4:2–6.
- Author: Moses ben Jacob Cordovero (Moshe Cordovero), 1522–1570.
- Catalog date: 16th–17th century (uncertain).
- Language: Hebrew.
- Script: Hebrew Sephardic semi-cursive semi-square.
- Layout: one column, 28 lines; left ruling and filler to justify; chapter headings in enlarged squared characters; some marginal additions and catchwords.
- Collection: Cairo Genizah Collection, University of Pennsylvania Center for Advanced Judaic Studies Library.
- OPenn's item page states the images and content are free of known copyright restrictions and in the public domain under the Creative Commons Public Domain Mark.

## Why this sample matters

This is a continuous page of Hebrew manuscript text in an identified scribal hand. It contains features relevant to KITAV's segmentation work: semi-cursive letterforms, regular lines, headings, marginal additions, and catchwords. It is closer to a real handwritten Hebrew book page than the 1931 printed ketubah used as a negative-control layout sample.

The catalog's one-column, 28-line description is not a human annotation. Four page sides from the same manuscript cannot establish general accuracy. This diagnostic evaluates only REG-01's page-region decision and preservation invariants; it does not establish HTR accuracy.

## Diagnostic handling

The first four folio sides are processed with fixed REG-01 parameters (`glyph_height_px=8`, `vertical_bins=24`), using grayscale + global Otsu. Source hashes, mask hashes, detector output, overlay, and full ink accounting are recorded. Images are uploaded only as a seven-day Actions artifact; no scan or derivative is committed to the repository.


## Photograph background and analysis crop

The initial REG-01 run on the web derivatives found ambiguous internal corridors on three of four pages, but visual inspection showed the orange candidates lay in the photographed page margins, not between two text columns. The original Otsu mask included the dark capture backdrop as foreground ink.

The revised probe first estimates the paper support using grayscale luminance and row/column coverage, then crops a separate analysis view. The downloaded source JPEG remains unchanged and is still hashed. Otsu binarization and REG-01 run only inside the crop. This preprocessing change is diagnostic-only; it does not modify the REG-01 detector or imply a production paper-boundary implementation.


## Four-page REG-01 diagnostic and photographic-background correction

The first four-page run used global Otsu on the complete photograph. It reported `needs_review` on three of four pages. Visual inspection of the overlays showed that the proposed bands were in the photographic page margins, not between text columns. The dark table/background outside the paper had been classified as foreground by global thresholding and had inflated the apparent side activity.

The research probe was therefore updated to:
1. detect the photographed paper support using grayscale `>= 100` and row/column bright-pixel coverage `>= 0.30`;
2. crop a separate analysis image only (no resize, rotation, cleanup, or overwrite of the source JPEG);
3. apply global Otsu and REG-01 only within that crop.

**After paper-support cropping, all four folio sides returned `single_column`, zero gutter candidates, and no review flags.** Each source mask was read-only and its ink count matched the assigned ink count exactly.

| Folio | Original dimensions | Paper crop `[x0,y0,x1,y1]` | Crop dimensions | Otsu | REG-01 | Ink = assigned |
|---|---:|---:|---:|---:|---|---:|
| 1r | 1321 × 1800 | [93, 82, 1321, 1694] | 1228 × 1612 | 128 | `single_column` | 160,922 |
| 1v | 1321 × 1800 | [0, 73, 1218, 1681] | 1218 × 1608 | 129 | `single_column` | 152,833 |
| 2r | 1321 × 1800 | [106, 96, 1321, 1707] | 1215 × 1611 | 126 | `single_column` | 143,299 |
| 2v | 1321 × 1800 | [0, 83, 1210, 1689] | 1210 × 1606 | 129 | `single_column` | 145,877 |

Original source JPEG SHA-256:
- 1r: `4db84acd1936dce9062632ee6dda70ea8c77ab04036a6e0795660b96ad5e6355`
- 1v: `4840a8020c68e74083ec539a17b5ea8bbc8d10fb76f363ae976f7d877ae54945`
- 2r: `6ef1e87feb94fe1ce5393929b1572876fc6e7a6bfed51fb4a9a079d1c799aff5`
- 2v: `573771da4e42bd9ac4e0ba576d4a827b1b23b8b0209ead5289d4e86831ef842c`

The crop is a derived analysis view, not a modified source. Crop hashes and mask hashes are stored in the machine-readable report; the source files remain unchanged.

## Interpretation limits

- These results show that paper-support cropping removed the three false review flags on the photographed page margins.
- They do **not** establish manuscript recognition accuracy, line segmentation accuracy, or region-IoU.
- The four folios are from one codex and the catalog's one-column/28-line description is not a human annotation.
- REG-01 remains an isolated research detector. No automatic split was produced or accepted.
- The updated diagnostic stores images only in a seven-day Actions artifact; no images or derivatives are committed.
