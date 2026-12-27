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
