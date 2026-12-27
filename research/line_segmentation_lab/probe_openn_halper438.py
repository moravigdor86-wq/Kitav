# -*- coding: utf-8 -*-
"""Four-page OPenn Hebrew manuscript diagnostic: Halper 438, Pardes rimonim.

The source JPEGs are public-domain-marked on the OPenn item page and are
downloaded only into a short-lived GitHub Actions artifact. No image is
committed to the repository.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "line_segmentation_lab"))
from reg_01_regions import detect_page_regions
from line_band_proposal import propose_line_bands

OUT = Path("out/openn_halper438")
ITEM_URL = "https://openn.library.upenn.edu/Data/0002/html/h438.html"
CATALOG_ITEM = "Halper 438 Pardes rimonim, 4:2-6"
BASE = "https://openn.library.upenn.edu/Data/0002/h438/data/web"
PAGES = [
    ("fol. 1r", "4803_0000_web.jpg"),
    ("fol. 1v", "4803_0001_web.jpg"),
    ("fol. 2r", "4803_0002_web.jpg"),
    ("fol. 2v", "4803_0003_web.jpg"),
]
GLYPH_HEIGHT_PX = 8
VERTICAL_BINS = 24
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "KITAV research diagnostic/1.0 (OPenn public manuscript)"})



def detect_paper_bounds(gray: np.ndarray) -> tuple[int, int, int, int]:
    """Find the photographed paper support, excluding dark capture background.

    This is a geometry-only crop: original pixels are never overwritten.
    A low luminance threshold identifies the large paper surface; text ink
    remains dark and does not define the page boundary.
    """
    paper_threshold = 100
    paper_like = gray >= paper_threshold
    row_coverage = paper_like.mean(axis=1)
    column_coverage = paper_like.mean(axis=0)
    active_rows = np.flatnonzero(row_coverage >= 0.30)
    active_columns = np.flatnonzero(column_coverage >= 0.30)
    if active_rows.size == 0 or active_columns.size == 0:
        raise RuntimeError("Could not identify a paper support from luminance")
    x0 = int(active_columns[0])
    x1 = int(active_columns[-1] + 1)
    y0 = int(active_rows[0])
    y1 = int(active_rows[-1] + 1)
    if (x1 - x0) < int(round(gray.shape[1] * 0.60)):
        raise RuntimeError("Detected paper support is too narrow to trust")
    if (y1 - y0) < int(round(gray.shape[0] * 0.60)):
        raise RuntimeError("Detected paper support is too short to trust")
    return x0, y0, x1, y1


def otsu_threshold(gray: np.ndarray) -> int:
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    levels = np.arange(256, dtype=np.float64)
    total = float(histogram.sum())
    cumulative_weight = np.cumsum(histogram)
    cumulative_sum = np.cumsum(histogram * levels)
    total_sum = float(cumulative_sum[-1])
    foreground_weight = total - cumulative_weight
    valid = (cumulative_weight > 0) & (foreground_weight > 0)
    variance = np.zeros(256, dtype=np.float64)
    mean_background = cumulative_sum[valid] / cumulative_weight[valid]
    mean_foreground = (
        (total_sum - cumulative_sum[valid]) / foreground_weight[valid]
    )
    variance[valid] = (
        cumulative_weight[valid] * foreground_weight[valid]
        * (mean_background - mean_foreground) ** 2
    )
    return int(np.argmax(variance))



def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pages = []
    thumbnails = []
    line_proposal_payload = None
    folio_1v_line_proposal_payload = None

    for index, (folio, filename) in enumerate(PAGES, start=1):
        url = f"{BASE}/{filename}"
        response = SESSION.get(url, timeout=(20, 90))
        response.raise_for_status()
        image_bytes = response.content
        if not image_bytes.startswith(bytes.fromhex("ffd8")) or not image_bytes.endswith(bytes.fromhex("ffd9")):
            raise RuntimeError(f"{folio}: response is not a complete JPEG")

        saved_name = f"halper438_{index:02d}.jpg"
        image_path = OUT / saved_name
        image_path.write_bytes(image_bytes)
        with Image.open(image_path) as opened:
            rgb = opened.convert("RGB")
            gray = np.asarray(rgb.convert("L"), dtype=np.uint8)

        paper_bbox = detect_paper_bounds(gray)
        paper_x0, paper_y0, paper_x1, paper_y1 = paper_bbox
        page_rgb = rgb.crop(paper_bbox)
        page_gray = gray[paper_y0:paper_y1, paper_x0:paper_x1]
        threshold = otsu_threshold(page_gray)
        mask = np.ascontiguousarray((page_gray <= threshold).astype(np.uint8))
        mask.setflags(write=False)
        mask_before = hashlib.sha256(mask.tobytes(order="C")).hexdigest()
        result = detect_page_regions(
            mask,
            glyph_height_px=GLYPH_HEIGHT_PX,
            vertical_bins=VERTICAL_BINS,
        )
        mask_after = hashlib.sha256(mask.tobytes(order="C")).hexdigest()
        if mask_before != mask_after:
            raise RuntimeError(f"{folio}: REG-01 modified the read-only mask")
        if result["source_ink_pixels"] != result["assigned_ink_pixels"]:
            raise RuntimeError(f"{folio}: ink accounting mismatch")
        if not result["source_preserved"]:
            raise RuntimeError(f"{folio}: source preservation failed")

        overlay = page_rgb.copy()
        draw = ImageDraw.Draw(overlay, "RGBA")
        for region in result.get("regions", []):
            region_x0, region_y0, region_x1, region_y1 = region["bbox"]
            draw.rectangle(
                (region_x0, region_y0, region_x1 - 1, region_y1 - 1),
                outline=(20, 180, 70, 230),
                width=3,
            )
        for candidate in result.get("candidates", []):
            candidate_x0, candidate_y0, candidate_x1, candidate_y1 = candidate["bbox"]
            draw.rectangle(
                (candidate_x0, candidate_y0, candidate_x1 - 1, candidate_y1 - 1),
                outline=(245, 150, 10, 240),
                width=4,
            )
        overlay_name = f"reg01_overlay_halper438_{index:02d}.png"
        overlay.save(OUT / overlay_name)

        if index == 1:
            proposal = propose_line_bands(mask)
            line_overlay = page_rgb.copy()
            line_draw = ImageDraw.Draw(line_overlay, "RGBA")
            line_font = ImageFont.load_default()
            for line in proposal["lines"]:
                bx0, by0, bx1, by1 = line["bbox_xyxy_analysis_crop"]
                line_draw.rectangle(
                    (bx0, by0, bx1 - 1, by1 - 1),
                    outline=(15, 145, 60, 235),
                    width=3,
                )
                tag_left = max(0, bx0 - 52)
                tag_top = max(0, by0 + 2)
                line_draw.rounded_rectangle(
                    (tag_left, tag_top, tag_left + 47, tag_top + 21),
                    radius=4,
                    fill=(255, 255, 255, 225),
                    outline=(15, 145, 60, 255),
                    width=2,
                )
                line_draw.text(
                    (tag_left + 4, tag_top + 4),
                    line["line_id"],
                    fill=(0, 90, 30, 255),
                    font=line_font,
                )
                line["bbox_xyxy_original_image"] = [
                    bx0 + paper_x0,
                    by0 + paper_y0,
                    bx1 + paper_x0,
                    by1 + paper_y0,
                ]
            line_overlay_name = "proposed_lines_folio_1r.png"
            line_overlay.save(OUT / line_overlay_name)
            line_proposal_payload = {
                "status": "ASSISTANT_PROPOSED_NOT_HUMAN_VERIFIED",
                "source": {
                    "item": CATALOG_ITEM,
                    "item_url": ITEM_URL,
                    "folio": folio,
                    "source_filename": saved_name,
                    "source_sha256": hashlib.sha256(image_bytes).hexdigest(),
                    "original_dimensions": [int(rgb.width), int(rgb.height)],
                    "paper_support_bbox_xyxy_original": [
                        paper_x0, paper_y0, paper_x1, paper_y1
                    ],
                    "paper_crop_sha256": hashlib.sha256(
                        page_rgb.tobytes()
                    ).hexdigest(),
                },
                "preprocessing": {
                    "method": "grayscale + global Otsu inside paper-support crop",
                    "threshold": threshold,
                    "mask_sha256": mask_before,
                    "mask_read_only": True,
                },
                "proposal": proposal,
                "coordinate_convention": {
                    "boxes": "half-open [x0,y0,x1,y1)",
                    "analysis_crop_origin_original": [paper_x0, paper_y0],
                    "reading_order": "top to bottom; Hebrew within each line reads RTL",
                },
                "review_requirements": [
                    "Human reviewer must inspect all proposed line boundaries against the source image.",
                    "Correct any missed, merged, split, or wrongly included lines before using the boxes as ground truth.",
                    "No CER/WER or line segmentation accuracy score is claimed.",
                ],
                "overlay": line_overlay_name,
            }
            (OUT / "proposed_line_annotation.json").write_text(
                json.dumps(line_proposal_payload, ensure_ascii=False, indent=2)
                + chr(10),
                encoding="utf-8",
            )


        if index == 2:
            baseline = propose_line_bands(mask)
            proposal_1v = propose_line_bands(
                mask,
                projection_x=(80, 1000),
                body_y=(130, 1350),
                smooth_window=5,
                minimum_peak_height=180.0,
                minimum_peak_distance=25,
                valley_margin=12,
            )
            line_overlay_1v = page_rgb.copy()
            line_draw_1v = ImageDraw.Draw(line_overlay_1v, "RGBA")
            line_font_1v = ImageFont.load_default()
            for line in proposal_1v["lines"]:
                bx0, by0, bx1, by1 = line["bbox_xyxy_analysis_crop"]
                line_draw_1v.rectangle(
                    (bx0, by0, bx1 - 1, by1 - 1),
                    outline=(10, 105, 215, 240),
                    width=3,
                )
                tag_left = max(0, bx0 - 52)
                tag_top = max(0, by0 + 2)
                line_draw_1v.rounded_rectangle(
                    (tag_left, tag_top, tag_left + 47, tag_top + 21),
                    radius=4,
                    fill=(255, 255, 255, 230),
                    outline=(10, 105, 215, 255),
                    width=2,
                )
                line_draw_1v.text(
                    (tag_left + 4, tag_top + 4),
                    line["line_id"],
                    fill=(0, 40, 120, 255),
                    font=line_font_1v,
                )
                line["bbox_xyxy_original_image"] = [
                    bx0 + paper_x0,
                    by0 + paper_y0,
                    bx1 + paper_x0,
                    by1 + paper_y0,
                ]
            line_overlay_name_1v = "proposed_lines_folio_1v.png"
            line_overlay_1v.save(OUT / line_overlay_name_1v)
            folio_1v_line_proposal_payload = {
                "status": "ASSISTANT_PROPOSED_NOT_HUMAN_VERIFIED",
                "evaluation_role": (
                    "EXPLORATORY_REVISED_PARAMETERS_AFTER_UNCHANGED_BASELINE_FAILURE"
                ),
                "source": {
                    "item": CATALOG_ITEM,
                    "item_url": ITEM_URL,
                    "folio": folio,
                    "source_filename": saved_name,
                    "source_sha256": hashlib.sha256(image_bytes).hexdigest(),
                    "original_dimensions": [int(rgb.width), int(rgb.height)],
                    "paper_support_bbox_xyxy_original": [
                        paper_x0, paper_y0, paper_x1, paper_y1
                    ],
                    "paper_crop_sha256": hashlib.sha256(
                        page_rgb.tobytes()
                    ).hexdigest(),
                },
                "preprocessing": {
                    "method": "grayscale + global Otsu inside paper-support crop",
                    "threshold": threshold,
                    "mask_sha256": mask_before,
                    "mask_read_only": True,
                },
                "baseline_comparison": {
                    "baseline_status": baseline["status"],
                    "baseline_detected_line_count": baseline["detected_line_count"],
                    "baseline_parameters": baseline["parameters"],
                    "revised_detected_line_count": proposal_1v["detected_line_count"],
                    "revised_parameters": proposal_1v["parameters"],
                    "parameter_changes": [
                        "projection x ROI widened to [80,1000)",
                        "body y ROI expanded to [130,1350)",
                        "moving-average window reduced from 11 to 5",
                    ],
                    "parameters_changed_after_visual_review": True,
                    "not_an_independent_holdout_score": True,
                },
                "proposal": proposal_1v,
                "coordinate_convention": {
                    "boxes": "half-open [x0,y0,x1,y1)",
                    "analysis_crop_origin_original": [paper_x0, paper_y0],
                    "reading_order": "top to bottom; Hebrew within each line reads RTL",
                },
                "review_requirements": [
                    "Human reviewer must inspect every proposed line boundary against the source image.",
                    "Check the upper text block and the chapter heading for split or merged rows.",
                    "Correct missed, merged, split, or wrongly included lines before treating boxes as ground truth.",
                    "Do not use these proposals for model training or accuracy scoring until human verification.",
                ],
                "overlay": line_overlay_name_1v,
            }
            (OUT / "proposed_line_annotation_folio_1v.json").write_text(
                json.dumps(folio_1v_line_proposal_payload, ensure_ascii=False, indent=2)
                + chr(10),
                encoding="utf-8",
            )

        pages.append({
            "folio": folio,
            "source_url": url,
            "image": {
                "filename": saved_name,
                "original_dimensions": [int(rgb.width), int(rgb.height)],
                "analysis_dimensions": [int(page_rgb.width), int(page_rgb.height)],
                "paper_support_bbox_xyxy": [
                    paper_x0, paper_y0, paper_x1, paper_y1
                ],
                "analysis_crop_origin_xy": [paper_x0, paper_y0],
                "paper_support_method": (
                    "grayscale >= 100; row and column coverage >= 0.30; "
                    "analysis crop only; source JPEG unchanged"
                ),
                "analysis_crop_sha256": hashlib.sha256(
                    page_rgb.tobytes()
                ).hexdigest(),
                "bytes": len(image_bytes),
                "sha256": hashlib.sha256(image_bytes).hexdigest(),
            },
            "binarization": {
                "method": "Pillow grayscale + NumPy global Otsu",
                "threshold": threshold,
                "mask_sha256_before": mask_before,
                "mask_sha256_after": mask_after,
                "read_only": True,
            },
            "detector_result": result,
            "overlay": overlay_name,
        })
        thumb = page_rgb.copy()
        thumb.thumbnail((340, 430))
        thumbnails.append((folio, thumb))
        print(json.dumps({
            "folio": folio,
            "dimensions": [int(rgb.width), int(rgb.height)],
            "status": result["status"],
            "reason": result["reason"],
            "candidate_count": len(result["candidates"]),
            "review_reasons": result["review_reasons"],
            "ink_pixels": result["source_ink_pixels"],
            "assigned_ink_pixels": result["assigned_ink_pixels"],
            "source_preserved": result["source_preserved"],
        }, ensure_ascii=False))
        time.sleep(0.5)

    contact = Image.new("RGB", (len(thumbnails) * 360, 480), "white")
    draw = ImageDraw.Draw(contact)
    for i, (folio, thumb) in enumerate(thumbnails):
        x = i * 360 + 10
        contact.paste(thumb, (x, 38))
        draw.text((x, 10), folio, fill="black")
    contact.save(OUT / "source_contact_sheet.jpg", quality=92)

    report = {
        "status": "OPENN_HEBREW_MANUSCRIPT_MULTI_PAGE_DIAGNOSTIC_NOT_GROUND_TRUTH",
        "item": ITEM_URL,
        "catalog": {
            "title": CATALOG_ITEM,
            "author": "Moses ben Jacob Cordovero (Moshe Cordovero), 1522–1570",
            "date": "16th–17th century (catalog dating)",
            "language": "Hebrew",
            "script": "Hebrew Sephardic semi-cursive semi-square",
            "layout": "One column, 28 lines; left rule, filler to justify",
            "features": "Marginal additions, enlarged chapter headings, catchwords",
            "rights": (
                "OPenn item page states images/content are free of known "
                "copyright restrictions and in the public domain (Public Domain Mark)"
            ),
        },
        "shared_preprocessing": {
            "paper_support_detection": "gray >= 100; row and column coverage >= 0.30",
            "action": "crop analysis view only; keep downloaded original JPEG immutable",
            "purpose": "remove dark photographic background before Otsu binarization",
        },
        "shared_detector_parameters": {
            "glyph_height_px": GLYPH_HEIGHT_PX,
            "vertical_bins": VERTICAL_BINS,
            "ruleset": "REG-01-draft-0.1",
        },
        "pages": pages,
        "line_band_proposal": (
            line_proposal_payload["proposal"]
            if line_proposal_payload is not None else None
        ),
        "folio_1v_line_band_proposal": folio_1v_line_proposal_payload,
        "evaluation_limits": [
            "The line-band annotation for folio 1r is assistant-proposed and not human-verified.",
            "The folio 1v proposal uses revised parameters after the unchanged-parameter baseline produced 27 proposals and visibly clipped line extents; the revised 28 proposals are exploratory, not an independent holdout score.",
            "Both folio line-band annotations are assistant-proposed and require human review.",
            "The catalog's one-column and line-count description is not a human region annotation.",
            "Four folio sides from one manuscript are not four independent manuscripts.",
            "No CER/WER or region-IoU accuracy score is calculated.",
            "This is a segmentation diagnostic, not an HTR evaluation.",
            "No source image or derivative is committed to the repository.",
        ],
    }
    (OUT / "multi_page_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + chr(10),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
