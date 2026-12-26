# -*- coding: utf-8 -*-
"""Run the research-only REG-01 detector on the public Cervera Bible fixture.

This is a diagnostic, not a ground-truth benchmark. It keeps the source JPEG
unchanged, derives a separate Otsu ink mask, and writes JSON + visual overlay.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "research/line_segmentation_lab"))
from reg_01_regions import detect_page_regions
SOURCE = ROOT / "research/line_segmentation_lab/fixtures/public/Cervera_Bible_14.jpg"
OUTPUT = ROOT / "results/reg01_public/Cervera_Bible_14"
OUTPUT.mkdir(parents=True, exist_ok=True)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    source_bytes = SOURCE.read_bytes()
    source_hash = sha256(source_bytes)
    # Copy exact original bytes into the CI artifact only (never rewrite the source).
    (OUTPUT / "source_original.jpg").write_bytes(source_bytes)

    with Image.open(SOURCE) as image:
        rgb = image.convert("RGB")
        if rgb.size != (1871, 2500):
            raise SystemExit(f"Unexpected source dimensions: {rgb.size}")
        gray = np.asarray(rgb.convert("L"), dtype=np.uint8)

    # A single, declared binarization: global Otsu, dark ink as foreground.
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    levels = np.arange(256, dtype=np.float64)
    total = float(histogram.sum())
    cumulative_weight = np.cumsum(histogram)
    cumulative_sum = np.cumsum(histogram * levels)
    total_sum = float(cumulative_sum[-1])
    foreground_weight = total - cumulative_weight
    valid = (cumulative_weight > 0) & (foreground_weight > 0)
    mean_background = np.zeros(256, dtype=np.float64)
    mean_foreground = np.zeros(256, dtype=np.float64)
    mean_background[valid] = cumulative_sum[valid] / cumulative_weight[valid]
    mean_foreground[valid] = (
        (total_sum - cumulative_sum[valid]) / foreground_weight[valid]
    )
    between_class_variance = np.zeros(256, dtype=np.float64)
    between_class_variance[valid] = (
        cumulative_weight[valid] * foreground_weight[valid]
        * (mean_background[valid] - mean_foreground[valid]) ** 2
    )
    threshold_value = int(np.argmax(between_class_variance))
    analysis_mask = np.ascontiguousarray((gray <= threshold_value).astype(np.uint8))
    analysis_mask.setflags(write=False)

    result = detect_page_regions(
        analysis_mask,
        glyph_height_px=32,
        vertical_bins=24,
    )

    # Diagnostic only: count how many vertical bins contain ink at each x.
    # This does not change REG-01's decision; it explains why a gutter was missed.
    vertical_bins = 24
    y_edges = np.linspace(0, analysis_mask.shape[0], vertical_bins + 1).astype(int)
    active_by_bin = np.zeros((vertical_bins, analysis_mask.shape[1]), dtype=bool)
    for index, (y0, y1) in enumerate(zip(y_edges[:-1], y_edges[1:])):
        column_counts = analysis_mask[y0:y1].sum(axis=0)
        active_by_bin[index] = column_counts >= max(3, int((y1 - y0) * 0.01))

    occupancy = active_by_bin.mean(axis=0)
    minimum_gutter_width = max(
        10, int(round(analysis_mask.shape[1] * 0.012)), int(round(32 * 1.5))
    )
    occupancy_profiles = {}
    for allowed_active_bins in (1, 2, 3, 4, 6):
        low_columns = occupancy <= (allowed_active_bins / vertical_bins + 1e-9)
        runs = []
        x = 0
        while x < analysis_mask.shape[1]:
            if not low_columns[x]:
                x += 1
                continue
            start = x
            while x < analysis_mask.shape[1] and low_columns[x]:
                x += 1
            end = x
            if (
                end - start >= int(round(minimum_gutter_width * 0.95))
                and start >= int(round(analysis_mask.shape[1] * 0.18))
                and end <= int(round(analysis_mask.shape[1] * 0.82))
            ):
                runs.append({"x0": start, "x1": end, "width_px": end - start})
        occupancy_profiles[str(allowed_active_bins)] = runs

    report = {
        "schema": "kitav_reg01_public_fixture_diagnostic.v1",
        "fixture": "Cervera_Bible_14.jpg",
        "source_path": "research/line_segmentation_lab/fixtures/public/Cervera_Bible_14.jpg",
        "source_bytes": len(source_bytes),
        "source_sha256": source_hash,
        "source_dimensions": [1871, 2500],
        "source_unchanged": sha256(SOURCE.read_bytes()) == source_hash,
        "binarization": {
            "method": "Pillow grayscale + NumPy global Otsu",
            "threshold": float(threshold_value),
            "foreground": "dark pixels",
            "derived_mask_only": True,
        },
        "detector_parameters": {
            "glyph_height_px": 32,
            "vertical_bins": 24,
            "module": "research/line_segmentation_lab/reg_01_regions.py",
            "ruleset": "REG-01-draft-0.1",
        },
        "catalog_reference": {
            "expected_body_columns": 2,
            "basis": "Wikimedia Commons file description: two columns, 31 lines each",
            "is_human_ground_truth": False,
        },
        "evaluation_status": "PUBLIC_FIXTURE_DIAGNOSTIC_NOT_GROUND_TRUTH",
        "diagnostic_only_column_occupancy_profiles": {
            "meaning": "Internal vertical corridors when allowing up to N occupied vertical bins, for diagnosis only; REG-01 decision remains unchanged.",
            "profiles_by_maximum_active_bins": occupancy_profiles,
        },
        "detector_result": result,
    }

    json_path = OUTPUT / "reg01_result.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    overlay = rgb.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")

    selected = result.get("selected_gutter")
    if selected:
        x0, _, x1, _ = selected["bbox"]
        draw.rectangle((x0, 0, x1, 2499), fill=(255, 180, 0, 70), outline=(255, 140, 0, 255), width=5)

    for index, region in enumerate(result.get("regions", []), start=1):
        x0, y0, x1, y1 = region["bbox"]
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(0, 190, 255, 255), width=8)
        draw.text((x0 + 12, y0 + 12), f"REG-01 region {index}", fill=(0, 80, 180, 255), stroke_width=2, stroke_fill=(255, 255, 255, 220))

    for candidate in result.get("candidates", []):
        x0, _, x1, _ = candidate["bbox"]
        draw.line((x0, 0, x0, 2499), fill=(255, 0, 180, 220), width=3)
        draw.line((x1, 0, x1, 2499), fill=(255, 0, 180, 220), width=3)

    overlay_path = OUTPUT / "reg01_overlay.png"
    overlay.save(overlay_path, format="PNG", optimize=True)

    summary = {
        "status": result["status"],
        "reason": result.get("reason"),
        "review_reasons": result.get("review_reasons"),
        "candidate_count": len(result.get("candidates", [])),
        "region_count": len(result.get("regions", [])),
        "source_sha256": source_hash,
        "source_preserved": result.get("source_preserved"),
        "source_ink_pixels": result.get("source_ink_pixels"),
        "assigned_ink_pixels": result.get("assigned_ink_pixels"),
        "otsu_threshold": int(threshold_value),
        "report": str(json_path.relative_to(ROOT)),
        "overlay": str(overlay_path.relative_to(ROOT)),
        "accuracy_claim": False,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
