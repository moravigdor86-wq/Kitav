# -*- coding: utf-8 -*-
"""Pure NumPy, research-only horizontal line-band proposal helper.

No network or file I/O is performed here, so synthetic tests can exercise the
algorithm independently of image download tools.
"""
from __future__ import annotations

import numpy as np
from typing import Any

def propose_line_bands(
    mask: np.ndarray,
    projection_x: tuple[int, int] = (180, 1150),
    body_y: tuple[int, int] = (146, 1330),
    smooth_window: int = 11,
    minimum_peak_height: float = 180.0,
    minimum_peak_distance: int = 25,
    valley_margin: int = 12,
) -> dict:
    """Produce review-only horizontal line-band proposals from row projection.

    The number 28 in the manuscript catalogue is recorded only as a comparison;
    it is never used to force, cap, or merge detections.
    """
    mask = np.asarray(mask) > 0
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D foreground array")
    x0, x1 = projection_x
    y0, y1 = body_y
    if not (0 <= x0 < x1 <= mask.shape[1] and 0 <= y0 < y1 <= mask.shape[0]):
        raise ValueError("projection ROI is outside the analysis mask")
    if smooth_window < 3 or smooth_window % 2 == 0:
        raise ValueError("smooth_window must be an odd integer >= 3")

    profile = mask[:, x0:x1].sum(axis=1).astype(np.float64)
    kernel = np.ones(smooth_window, dtype=np.float64) / smooth_window
    smooth = np.convolve(profile, kernel, mode="same")
    raw_peaks = [
        y for y in range(max(1, y0), min(y1, len(smooth) - 1))
        if smooth[y] >= smooth[y - 1]
        and smooth[y] >= smooth[y + 1]
        and smooth[y] > minimum_peak_height
    ]

    peaks: list[int] = []
    for y in raw_peaks:
        if peaks and y - peaks[-1] < minimum_peak_distance:
            if smooth[y] > smooth[peaks[-1]]:
                peaks[-1] = y
        else:
            peaks.append(y)

    if not peaks:
        return {
            "status": "NO_LINE_PEAKS_FOUND",
            "detected_line_count": 0,
            "lines": [],
            "parameters": {
                "projection_x": [x0, x1],
                "body_y": [y0, y1],
                "smooth_window": smooth_window,
                "minimum_peak_height": minimum_peak_height,
                "minimum_peak_distance": minimum_peak_distance,
                "valley_margin": valley_margin,
            },
        }

    boundaries = [y0]
    for left, right in zip(peaks[:-1], peaks[1:]):
        valley_start = left + valley_margin
        valley_end = right - valley_margin
        if valley_end < valley_start:
            raise RuntimeError(
                f"No valley search interval between detected peaks {left} and {right}"
            )
        valley = int(
            np.argmin(smooth[valley_start:valley_end + 1]) + valley_start
        )
        boundaries.append(valley)
    boundaries.append(y1)

    lines = []
    for index, (top, bottom, peak) in enumerate(
        zip(boundaries[:-1], boundaries[1:], peaks), start=1
    ):
        band = mask[top:bottom, x0:x1]
        column_counts = band.sum(axis=0)
        active_columns = np.flatnonzero(column_counts >= 2)
        if active_columns.size == 0:
            raise RuntimeError(f"Detected line {index} contains no active columns")
        left = int(active_columns[0] + x0)
        right = int(active_columns[-1] + x0 + 1)
        active_rows = np.flatnonzero(band.sum(axis=1) >= 2)
        if active_rows.size == 0:
            raise RuntimeError(f"Detected line {index} contains no active rows")
        ink_top = int(active_rows[0] + top)
        ink_bottom = int(active_rows[-1] + top + 1)
        lines.append({
            "line_id": f"L{index:02d}",
            "reading_order": index,
            "bbox_xyxy_analysis_crop": [left, int(top), right, int(bottom)],
            "peak_y_analysis_crop": int(peak),
            "peak_projection_px": round(float(smooth[peak]), 2),
            "band_height_px": int(bottom - top),
            "ink_vertical_extent_y_analysis_crop": [ink_top, ink_bottom],
            "ink_pixel_count": int(band[:, active_columns].sum()),
            "status": "ASSISTANT_PROPOSED_NOT_HUMAN_VERIFIED",
        })

    return {
        "status": "ASSISTANT_PROPOSED_NOT_HUMAN_VERIFIED",
        "detected_line_count": len(lines),
        "catalog_expected_main_body_lines": 28,
        "catalog_count_used_as_comparison_only": True,
        "heading_and_folio_marks_excluded_by_body_roi": True,
        "parameters": {
            "projection_x": [x0, x1],
            "body_y": [y0, y1],
            "smooth_window": smooth_window,
            "minimum_peak_height": minimum_peak_height,
            "minimum_peak_distance": minimum_peak_distance,
            "valley_margin": valley_margin,
        },
        "lines": lines,
    }
