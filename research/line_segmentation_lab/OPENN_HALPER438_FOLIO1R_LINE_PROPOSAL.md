# Halper 438 fol. 1r — proposed line-band annotation

Status: `ASSISTANT_PROPOSED_NOT_HUMAN_VERIFIED`. This is a visual proposal for review, not ground truth and not a measured line-segmentation accuracy result.

## Source and preserved preprocessing

- Source: OPenn, Halper 438, *Pardes rimonim*, fol. 1r.
- Item: https://openn.library.upenn.edu/Data/0002/html/h438.html
- Original image: 1321 × 1800 px.
- Original JPEG SHA-256: `4db84acd1936dce9062632ee6dda70ea8c77ab04036a6e0795660b96ad5e6355`.
- Detected paper support in original-image coordinates: `[93, 82, 1321, 1694)`.
- Analysis crop: 1228 × 1612 px; crop SHA-256: `98d5b613d08ee9817f7714088d3c286459a742e98a0277461bb50af80c177b8b`.
- Grayscale conversion and global Otsu threshold: 128.
- The original JPEG was not altered; paper support was a separate crop for analysis.

## Proposal method

A pure NumPy helper in `line_band_proposal.py` performs horizontal row projection in the handwritten-body region and finds local peaks after a moving average. The number of lines in the catalogue is used only as an independent comparison; it does not force or cap the detected count.

| Parameter | Value |
|---|---:|
| Projection x-ROI | [180, 1150) px in paper crop |
| Body y-ROI | [146, 1330) px in paper crop |
| Moving average | 11 px |
| Minimum peak height | 180 foreground pixels |
| Minimum peak separation | 25 px |
| Valley-search margin | 12 px |
| Detected peaks / proposal bands | 28 |
| Catalogue description | 28 lines |

The helper produced 28 non-overlapping valley-bounded horizontal bands. Each box is half-open `[x0,y0,x1,y1)`. The JSON records both paper-crop coordinates and original-image coordinates. The separate overlay labels the proposed lines L01–L28 in top-to-bottom order. Hebrew text inside each line is expected to be read from right to left.

## Output and validation status

- Machine-readable proposal: `proposed_line_annotation.json` in the short-lived GitHub Actions artifact.
- Visual overlay: `proposed_lines_folio_1r.png` in that same artifact.
- Source JPEG and all four tested folio sides are retained in the same seven-day artifact only.
- Two synthetic tests exercise the new helper (28 separated horizontal lines; empty body ROI).
- The proposal has not been human-reviewed. No boundary IoU, CER, WER, or HTR accuracy is claimed.
- Do not feed the proposal into model training or report it as ground truth until a human reviewer checks every line boundary and corrects any missed, merged, split, or extraneous line.

The detector and proposal helper remain in the research laboratory and are not integrated into the KITAV product pipeline.
