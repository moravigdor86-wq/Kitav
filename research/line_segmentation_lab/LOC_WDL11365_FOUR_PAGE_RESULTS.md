# REG-01 multi-page observation — LOC WDL 11365

Status: `RESEARCH_DIAGNOSTIC` — four pages from one manuscript; not human-verified ground truth and not product acceptance.

## Source and scope

- Library of Congress / World Digital Library item: [Torah with Haftarah Selections](https://www.loc.gov/item/2021667536/)
- Resource: [gdcwdl.wdl_11365](https://www.loc.gov/resource/gdcwdl.wdl_11365/)
- Catalog description: Yemenite square Hebrew script, dated 1485; two columns and 25 lines per column.
- Pages sampled: sequence pages 10, 120, 200, and 280.
- All pages processed as 25% derivatives from the official LOC IIIF service.
- Same detector parameters on all four pages: `glyph_height_px=8`, `vertical_bins=24`, ruleset `REG-01-draft-0.1`.
- Per page: Pillow grayscale conversion and NumPy global Otsu threshold.
- Images and overlays were stored only in a seven-day GitHub Actions artifact. No source image or derivative is committed to the repository.

The catalog's two-column description is useful source metadata, but it is not a human annotation of the exact body-region boundaries. This report therefore does not calculate segmentation accuracy or claim human-verified ground truth.

## Results

| Page | Image dimensions | Otsu | REG-01 result | Candidate width | Review-only evidence |
|---|---:|---:|---|---:|---|
| 10 | 927 × 1097 | 75 | `needs_review` | 46 px | Original dispersed-mark fallback |
| 120 | 927 × 1103 | 71 | `needs_review` | 73 px | Relative-density valley |
| 200 | 927 × 1097 | 72 | `needs_review` | 73 px | Relative-density valley |
| 280 | 927 × 1097 | 68 | `needs_review` | 73 px | Relative-density valley |

### Page-level metrics

All four pages returned one `full_page` region and no selected automatic split. Every candidate had `strong_candidate=false` and `review_required=true`.

| Page | Blank vertical-bin ratio | Side vertical coverage | Row coactivity | Ink ratio in candidate | Relative-density ratio | Central active ratio | Ink pixels preserved |
|---|---:|---|---:|---:|---:|---:|---:|
| 10 | 0.7500 | [1.0000, 1.0000] | 1.0000 | 0.028972 | — | — | 191,587 / 191,587 |
| 120 | 0.0417 | [0.9583, 1.0000] | 1.0000 | 0.109092 | 0.3720 | 0.4315 | 189,857 / 189,857 |
| 200 | 0.0833 | [0.9167, 1.0000] | 1.0000 | 0.090458 | 0.3105 | 0.4064 | 185,497 / 185,497 |
| 280 | 0.0833 | [1.0000, 0.9583] | 1.0000 | 0.060988 | 0.2309 | 0.2723 | 174,617 / 174,617 |

The original 25% derivative SHA-256 values are:

- Page 10: `fa76e3d01d8dbf0a3da3c45dab49d467384627fb2f9d3d1dd3d4b13dc4a14e50`
- Page 120: `29fe385a11312237d2d7ca6d14e874f32e72b2166e28caa2e3e793160ee72a88`
- Page 200: `b20e962ee83bc337ec2c3d9ab40771a1772ba46849bdbb4fe9eedee28d17d0a1`
- Page 280: `612c3fdcf17fe69a195f1ca5cc01522662596856ffdba881b2242f78fc99323b`

For every page, the source analysis mask SHA-256 was identical before and after detection; the mask was read-only; and assigned ink pixels exactly equaled source ink pixels.

## Why the second review path was needed

Before the relative-density fallback was added, pages 120, 200, and 280 returned `single_column` even though their body text is visibly arranged in two columns. Notes and marginalia occupy much of the central space, so a continuous low-ink corridor cannot be required for a review warning.

The added fallback searches only near the center of the page for a band 4–8% of page width where:
- the central ink density is no more than 50% of the lower-density adjacent 2% strip;
- at least 15% of its columns show ink across the vertical bins;
- both sides have sustained vertical activity; and
- horizontal activity on the two sides is sufficiently co-active.

On pages 120, 200, and 280 this produced a review candidate with relative-density ratios 0.3720, 0.3105, and 0.2309 respectively. The fallback can only add a non-strong candidate and route the page to `needs_review`. It does not create a strong candidate, select a gutter, or permit an automatic split.

Page 10 continues to use the earlier dispersed-mark fallback. Its result is unchanged.

## Safety and evaluation limits

- No automatic split was made on any of the four pages.
- All original ink pixels were preserved and accounted for.
- Existing synthetic single-column, aligned-row, narrow-gutter, and multi-column regression tests remain part of the suite.
- These are four pages of one manuscript, not four independent manuscripts.
- No human-reviewed region annotation or boundary IoU score has been created.
- REG-01 remains `CONFLICT_TESTED`; it is not `REAL_IMAGE_VALIDATED` or `PRODUCT_ACCEPTED`.
- REG-01 remains isolated from the KITAV product pipeline.

## Rights and distribution

The official LOC World Digital Library record presents the digitized material for reuse, but the originating collection is identified as the National Library of Israel. The exact conditions for this item have not been independently confirmed with the originating collection. Therefore no image or derivative is committed to the repository or redistributed as a permanent fixture.
