# -*- coding: utf-8 -*-
"""Synthetic safeguards for the research-only line-band proposal helper."""
from __future__ import annotations

import numpy as np

from research.line_segmentation_lab.line_band_proposal import propose_line_bands


def _synthetic_28_line_mask() -> np.ndarray:
    mask = np.zeros((1612, 1228), dtype=bool)
    # A small folio/header mark sits above the body ROI and must be excluded.
    mask[85:105, 520:670] = True
    centers = np.linspace(165, 1308, 28).astype(int)
    for index, center in enumerate(centers):
        y0 = center - 4
        y1 = center + 5
        # Slightly irregular and sloping strokes to avoid a perfectly uniform fixture.
        for x in range(320, 1050):
            shift = int(round(2.0 * np.sin((x / 43.0) + index)))
            top = max(0, y0 + shift)
            bottom = min(mask.shape[0], y1 + shift)
            mask[top:bottom, x] = True
    return mask


def test_detects_28_synthetic_lines_without_using_catalog_count_as_a_limit():
    mask = _synthetic_28_line_mask()
    before = mask.copy()
    result = propose_line_bands(mask)

    assert result["status"] == "ASSISTANT_PROPOSED_NOT_HUMAN_VERIFIED"
    assert result["detected_line_count"] == 28
    assert result["catalog_count_used_as_comparison_only"] is True
    assert len(result["lines"]) == 28
    assert result["lines"][0]["line_id"] == "L01"
    assert result["lines"][-1]["line_id"] == "L28"
    assert all(
        result["lines"][index]["bbox_xyxy_analysis_crop"][3]
        <= result["lines"][index + 1]["bbox_xyxy_analysis_crop"][1]
        for index in range(27)
    )
    assert np.array_equal(mask, before)



def test_alternate_page_geometry_and_smoothing_parameters_are_supported():
    mask = _synthetic_28_line_mask()
    before = mask.copy()
    result = propose_line_bands(
        mask,
        projection_x=(80, 1100),
        body_y=(130, 1350),
        smooth_window=5,
    )

    assert result["status"] == "ASSISTANT_PROPOSED_NOT_HUMAN_VERIFIED"
    assert result["detected_line_count"] == 28
    assert result["parameters"]["projection_x"] == [80, 1100]
    assert result["parameters"]["body_y"] == [130, 1350]
    assert result["parameters"]["smooth_window"] == 5
    assert np.array_equal(mask, before)


def test_empty_body_roi_returns_no_peaks_and_keeps_input_unchanged():
    mask = np.zeros((1612, 1228), dtype=bool)
    mask[90:120, 500:700] = True
    before = mask.copy()
    result = propose_line_bands(mask)

    assert result["status"] == "NO_LINE_PEAKS_FOUND"
    assert result["detected_line_count"] == 0
    assert result["lines"] == []
    assert np.array_equal(mask, before)
