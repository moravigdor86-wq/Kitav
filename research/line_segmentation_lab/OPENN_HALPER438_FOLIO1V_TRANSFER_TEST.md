# Halper 438 fol. 1v — parameter-transfer diagnostic

Status: ASSISTANT_PROPOSED_NOT_HUMAN_VERIFIED. The boxes are review proposals only; this document does not establish line-segmentation accuracy or ground truth.

## Source and preservation

- OPenn item: https://openn.library.upenn.edu/Data/0002/html/h438.html
- Folio: 1v; original image: 1321 × 1800 px.
- Original JPEG SHA-256: 4840a8020c68e74083ec539a17b5ea8bbc8d10fb76f363ae976f7d877ae54945.
- Paper-support crop in original coordinates: [0, 73, 1218, 1681); crop size: 1218 × 1608 px.
- Paper-crop SHA-256: f07a19d2cbf5f4f35b0f9523ec03ba4216ac9251647b0593d72aaa1531ae2e8d.
- Grayscale + global Otsu threshold: 129.
- Read-only analysis-mask SHA-256: 5dd7c360f92349d1178a471b84b88202e90d1723cfd81fa0de2b436db080a368.
- The original JPEG is not modified. The mask is read-only and its hash is checked before and after region analysis.

## Unchanged-parameter transfer check

The exact folio 1r line-proposal defaults were first applied to folio 1v without tuning:

| Parameter | Folio 1r defaults |
|---|---:|
| Projection x-ROI | [180, 1150) |
| Body y-ROI | [146, 1330) |
| Moving-average window | 11 px |
| Minimum peak height | 180 foreground pixels |
| Minimum peak separation | 25 px |
| Valley-search margin | 12 px |
| Proposals on folio 1v | 27 |

The unchanged output clipped the left edge of parts of the text and joined part of the upper text block. This is a transfer failure even though the count (27) is close to the catalogue description. The count alone is not a quality measure.

## Exploratory revised proposal

After reviewing the baseline output, the following parameters were tested on the same folio:

| Parameter | Revised value |
|---|---:|
| Projection x-ROI | [80, 1000) |
| Body y-ROI | [130, 1350) |
| Moving-average window | 5 px |
| Minimum peak height | 180 foreground pixels |
| Minimum peak separation | 25 px |
| Valley-search margin | 12 px |
| Proposed bands | 28 |

This produces 28 non-overlapping proposal bands in the image overlay. The revised proposal visually covers the leftward text extent and separates the upper text rows more consistently. The catalogue's 28-line description is used only for comparison and does not force the detector output.

IMPORTANT: these are parameters tuned after inspecting folio 1v. The revised count is an exploratory result, not an independent holdout score, not a line-F1 result, and not confirmation that all 28 boundaries are correct. The chapter heading and upper block require human review.

## Artifacts and next validation

The short-lived GitHub Actions artifact contains:

- proposed_lines_folio_1v.png — overlay with labels L01–L28.
- proposed_line_annotation_folio_1v.json — source identity, hashes, parameters, boxes in analysis-crop and original-image coordinates, plus review warnings.
- multi_page_report.json — combined region diagnostic and both folio proposals.
- The source scans remain in the artifact only; no manuscript image or derivative is committed to the repository.

Before using any boxes as reference annotations, a human reviewer must inspect every boundary and correct any missed, merged, split, or extraneous line. Only then can line-detection precision/recall/F1 be computed. The four folio sides still come from one manuscript and do not represent four independent manuscripts.
