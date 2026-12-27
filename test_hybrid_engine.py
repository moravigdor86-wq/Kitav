# -*- coding: utf-8 -*-
"""Public-safe regression tests for Kitav's multi-view line segmenter.

All pages are generated deterministically at test time. No personal documents,
OCR transcripts, or user-provided images are stored in this repository.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "kitav_engine"
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ROOT))

from segmentation_lab.hybrid import segment_page_hybrid  # noqa: E402
from segmentation_lab.geometry_refine import refine_line_geometry  # noqa: E402


def _synthetic_color_page() -> Image.Image:
    """Create a repeatable page with 24 blue-ink text-like rows and one large gap."""
    image = Image.new("RGB", (900, 1050), (246, 238, 204))
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(2026)
    y = 55
    for row_index in range(24):
        if row_index == 3:
            y += 28  # Deliberate paragraph-sized gap for anomaly detection.
        x = 70 + int(rng.integers(-10, 20))
        for _ in range(12):
            width = int(rng.integers(22, 52))
            center_y = y - 1 + int(rng.integers(-3, 4))
            points = []
            for xx in range(x, x + width, 3):
                yy = center_y + int(5 * math.sin((xx - x) / max(8, width) * math.pi)
                                    + rng.integers(-2, 3))
                points.append((xx, yy))
            if len(points) > 1:
                draw.line(points, fill=(24, 43, 119), width=int(rng.integers(2, 5)))
            if rng.random() < 0.6:
                draw.line((x + width // 2, center_y - 7, x + width // 2, center_y + 2),
                          fill=(24, 43, 119), width=2)
            x += width + int(rng.integers(7, 16))
        y += 36
    return image


def test_synthetic_color_page_multiview_consensus():
    image = _synthetic_color_page()
    entries, diag = segment_page_hybrid(image)
    assert len(entries) == 24
    assert diag["page_structural_score"] >= 80
    counts = diag["view_peak_counts"]
    assert len(counts) >= 4
    assert len(set(counts.values())) == 1, counts
    assert next(iter(counts.values())) == len(entries)
    assert diag["views"]["chroma"]["available"] is True
    assert all(len(item["polygon"]) >= 4 for item in entries)
    geometry = diag["geometry_refinement"]
    assert geometry["path_coverage_mean"] > 0.50
    assert all(item["geometry_refinement"].get("ink_retention_ratio", 0) > 0.80
               for item in entries)
    assert diag["line_spacing_anomalies"]
    assert diag["line_spacing_anomalies"][0]["between_lines"] == [3, 4]
    assert diag["line_spacing_anomalies"][0]["kind"] == \
        "large_gap_possible_missing_line_or_paragraph_break"


def test_line_polygons_do_not_overlap():
    image = _synthetic_color_page()
    entries, _ = segment_page_hybrid(image)
    masks = []
    for entry in entries:
        layer = Image.new("1", image.size, 0)
        ImageDraw.Draw(layer).polygon([tuple(point) for point in entry["polygon"]], fill=1)
        masks.append(np.asarray(layer, dtype=np.uint8))
    for current, following in zip(masks, masks[1:]):
        assert int((current & following).sum()) == 0


def test_grayscale_fallback_without_chroma():
    image = _synthetic_color_page().convert("L").convert("RGB")
    entries, diag = segment_page_hybrid(image)
    assert len(entries) == 24
    assert diag["views"]["chroma"]["available"] is False
    assert "chromatic_ink" not in diag["views"]["view_names"]
    assert diag["page_structural_score"] >= 75


def test_synthetic_slanted_lines():
    image = Image.new("RGB", (900, 650), "white")
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(42)
    for y in [70, 125, 180, 235, 310, 365, 420, 475, 530]:
        x = int(80 + rng.integers(-20, 20))
        while x < 820:
            width = int(rng.integers(15, 60))
            points = []
            for xx in range(x, min(820, x + width), 3):
                yy = int(y + 0.015 * (x - 450) + rng.integers(-5, 6))
                points.append((xx, yy))
            if len(points) > 1:
                draw.line(points, fill=(10, 30, 120), width=int(rng.integers(2, 5)))
            x += width + int(rng.integers(4, 18))
    entries, diag = segment_page_hybrid(image)
    assert len(entries) == 9
    assert diag["page_structural_score"] >= 80
    assert diag["status"] == "good_internal_agreement"


def test_geometry_refinement_tracks_curved_lines_and_touching_component():
    width, height = 800, 300
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    curves = [
        lambda x: 55 + 10 * math.sin(x / 95.0),
        lambda x: 125 + 8 * math.sin(x / 110.0 + 0.4),
        lambda x: 195 + 7 * math.cos(x / 100.0),
    ]
    for fn in curves:
        for x in range(35, 760, 24):
            y = fn(x)
            draw.line((x, y - 8, x + 10, y - 2), fill=(10, 30, 110), width=3)
            draw.line((x + 4, y - 1, x + 12, y + 7), fill=(10, 30, 110), width=2)
            if x % 5 == 0:
                draw.ellipse((x + 13, y - 10, x + 16, y - 7), fill=(10, 30, 110))
    bridge_x = 350
    draw.line((bridge_x, curves[1](bridge_x), bridge_x, curves[2](bridge_x)),
              fill=(10, 30, 110), width=2)
    rgb = np.asarray(image.convert("RGB"))
    mask = (np.min(rgb, axis=2) < 200).astype(np.uint8) * 255
    entries = []
    for index, cy in enumerate((55, 125, 195), 1):
        entries.append({"id": f"line_{index}", "center_y": cy,
                        "bbox": [0, cy - 25, width, cy + 25],
                        "polygon": [[0, cy - 20], [width, cy - 20],
                                    [width, cy + 20], [0, cy + 20]],
                        "crop": image.crop((0, cy - 25, width, cy + 25)),
                        "review_required": False, "review_reasons": []})
    refined, diag = refine_line_geometry(image, mask, entries, pitch=70, glyph_h=18)
    assert len(refined) == 3
    assert diag["curve_line_count"] == 3
    assert diag["potential_cross_line_component_count"] >= 1
    assert all(item["geometry_refinement"]["status"] == "refined" for item in refined)
    assert all(len(item["line_center_path"]) >= 10 for item in refined)
    assert all(item["geometry_refinement"]["ink_retention_ratio"] > 0.98 for item in refined)
    assert any("רכיב_דיו_חוצה_גבול_בין_שורות" in item["review_reasons"] for item in refined)


def test_refined_crops_mask_out_pixels_outside_line_polygon():
    image = _synthetic_color_page()
    entries, _ = segment_page_hybrid(image)
    for item in entries:
        x0, y0, x1, y1 = item["bbox"]
        local = [(int(round(x - x0)), int(round(y - y0))) for x, y in item["polygon"]]
        mask = Image.new("L", item["crop"].size, 0)
        ImageDraw.Draw(mask).polygon(local, fill=255)
        outside = np.asarray(mask) == 0
        pixels = np.asarray(item["crop"])
        if outside.any():
            assert len(np.unique(pixels[outside].reshape(-1, 3), axis=0)) <= 2


def test_coordinates_and_ids_are_valid():
    image = _synthetic_color_page()
    entries, _ = segment_page_hybrid(image)
    ids = [entry["id"] for entry in entries]
    assert len(ids) == len(set(ids))
    for entry in entries:
        x0, y0, x1, y1 = entry["bbox"]
        assert 0 <= x0 < x1 <= image.width
        assert 0 <= y0 < y1 <= image.height
        for x, y in entry["polygon"]:
            assert 0 <= x <= image.width
            assert 0 <= y <= image.height


def test_selector_prefers_hybrid_only_with_good_structural_signals():
    import lab
    local = {"status": "success", "line_count": 24,
             "predictions": [{"bbox": [0, i * 30, 100, i * 30 + 25]} for i in range(24)]}
    hybrid_predictions = [{"bbox": [0, i * 30, 100, i * 30 + 25], "center_y": i * 30 + 12}
                          for i in range(24)]
    hybrid = {"status": "success", "line_count": 24, "predictions": hybrid_predictions,
              "diagnostics": {"page_structural_score": 91, "review_line_count": 1,
                              "mean_support_ratio": 1.0, "estimated_pitch_px": 30,
                              "views": {"view_names": ["a", "b", "c", "d"]}}}
    assert lab.select_segmentation(local, hybrid)["selected_engine"] == "hybrid_multiview"
    weak = {**hybrid, "diagnostics": {**hybrid["diagnostics"], "page_structural_score": 40}}
    assert lab.select_segmentation(local, weak)["selected_engine"] == "legacy_local_fallback"
