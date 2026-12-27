# -*- coding: utf-8 -*-
"""REG-01 research-only page-region and column candidate detector.

This module is intentionally isolated from the KITAV product pipeline. It
detects broad vertical gutters before line grouping; it does not segment lines,
change pixels, erase marks, or determine reading order.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def _sha256_array(array: np.ndarray) -> str:
    """Hash the exact contiguous bytes and dtype representation of an array."""
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def _candidate_runs(low_columns: np.ndarray, width: int, minimum_width: int) -> list[tuple[int, int]]:
    """Return internal contiguous low-ink runs using half-open x coordinates."""
    runs: list[tuple[int, int]] = []
    x = 0
    while x < width:
        if not bool(low_columns[x]):
            x += 1
            continue
        start = x
        while x < width and bool(low_columns[x]):
            x += 1
        end = x
        if (end - start >= minimum_width
                and start >= int(round(width * 0.18))
                and end <= int(round(width * 0.82))):
            runs.append((start, end))
    return runs


def detect_page_regions(
    mask: np.ndarray,
    glyph_height_px: float,
    vertical_bins: int = 24,
) -> dict[str, Any]:
    """Detect a possible two-column gutter without modifying the source mask.

    Input convention: a two-dimensional array where nonzero pixels are ink.
    A split is proposed only when a wide, vertically sustained low-ink corridor
    has meaningful writing regions on both sides and the horizontal activity
    of those sides is not strongly aligned. Aligned wide gaps remain ambiguous.

    The returned region boxes partition the full page. Ink in a gutter is
    counted, retained within one of those regions, and explicitly flagged.
    """
    source = np.asarray(mask)
    if source.ndim != 2:
        raise ValueError("REG-01 expects a two-dimensional ink mask")
    height, width = source.shape
    if height < 64 or width < 64:
        raise ValueError("REG-01 requires a page mask of at least 64x64 pixels")
    if not np.isfinite(float(glyph_height_px)) or float(glyph_height_px) <= 0:
        raise ValueError("glyph_height_px must be a positive finite number")
    if not isinstance(vertical_bins, int) or not 8 <= vertical_bins <= 64:
        raise ValueError("vertical_bins must be an integer between 8 and 64")

    source_hash_before = _sha256_array(source)
    ink = np.ascontiguousarray(source > 0)
    ink_pixels = int(ink.sum())
    full_region = {
        "column_id": "full_page",
        "bbox": [0, 0, int(width), int(height)],
        "ink_pixels": ink_pixels,
    }

    if ink_pixels == 0:
        source_hash_after = _sha256_array(source)
        return {
            "status": "needs_review",
            "reason": "page_without_ink",
            "review_required": True,
            "review_reasons": ["page_without_ink"],
            "regions": [full_region],
            "candidates": [],
            "selected_gutter": None,
            "source_shape": [int(height), int(width)],
            "source_dtype": str(source.dtype),
            "source_sha256": source_hash_before,
            "source_sha256_after": source_hash_after,
            "source_ink_pixels": 0,
            "assigned_ink_pixels": 0,
            "source_preserved": source_hash_before == source_hash_after,
            "ruleset": "REG-01-draft-0.1",
        }

    y_edges = np.linspace(0, height, vertical_bins + 1).astype(int)
    active_by_bin = np.zeros((vertical_bins, width), dtype=bool)
    for index, (y0, y1) in enumerate(zip(y_edges[:-1], y_edges[1:])):
        column_counts = ink[y0:y1].sum(axis=0)
        minimum_column_ink = max(3, int((y1 - y0) * 0.01))
        active_by_bin[index] = column_counts >= minimum_column_ink

    # A column occupied in at most one vertical bin may be an isolated mark,
    # not a sustained text column. Such sparse marks do not cancel a gutter.
    # Keep automatic candidate discovery strict. A separate relaxed pass below
    # is used only to raise needs_review; it can never trigger an automatic split.
    low_occupancy_limit = (1.0 / vertical_bins) + 1e-9
    low_columns = active_by_bin.mean(axis=0) <= low_occupancy_limit
    minimum_gutter_width = max(
        10,
        int(round(width * 0.012)),
        int(round(float(glyph_height_px) * 1.5)),
    )
    minimum_candidate_width = max(8, int(round(minimum_gutter_width * 0.95)))
    runs = _candidate_runs(low_columns, width, minimum_candidate_width)

    candidates: list[dict[str, Any]] = []
    for start, end in runs:
        gutter_width = end - start
        gutter_ink = ink[:, start:end]
        blank_bins = []
        for y0, y1 in zip(y_edges[:-1], y_edges[1:]):
            pixels_in_bin = int(gutter_ink[y0:y1].sum())
            allowed_sparse_ink = max(2, int(gutter_width * (y1 - y0) * 0.0005))
            blank_bins.append(pixels_in_bin <= allowed_sparse_ink)
        blank_ratio = float(np.mean(blank_bins))

        left_side = ink[:, :start]
        right_side = ink[:, end:]
        sides = (left_side, right_side)
        side_coverage: list[float] = []
        active_rows: list[np.ndarray] = []
        for side in sides:
            per_bin_counts = np.asarray([
                int(side[y0:y1].sum()) for y0, y1 in zip(y_edges[:-1], y_edges[1:])
            ])
            minimum_region_ink = max(
                10, int(side.shape[1] * (height / vertical_bins) * 0.001)
            )
            side_coverage.append(float(np.mean(per_bin_counts >= minimum_region_ink)))
            active_rows.append(side.sum(axis=1) >= 3)

        minimum_side_width = min(start, width - end)
        valid_two_sided_evidence = (
            minimum_side_width >= int(round(width * 0.20))
            and min(side_coverage) >= 0.65
            and min(float(left_side.mean()), float(right_side.mean())) >= 0.001
        )
        simultaneous_rows = int(np.logical_and(active_rows[0], active_rows[1]).sum())
        overlap_denominator = max(
            1, min(int(active_rows[0].sum()), int(active_rows[1].sum()))
        )
        row_coactivity = float(simultaneous_rows / overlap_denominator)
        gutter_ink_pixels = int(gutter_ink.sum())
        gutter_ink_ratio = float(gutter_ink_pixels / max(1, gutter_ink.size))

        review_reasons: list[str] = []
        if gutter_width < minimum_gutter_width:
            review_reasons.append("gutter_too_narrow")
        if blank_ratio < 0.90:
            review_reasons.append("gutter_not_continuously_clear")
        if not valid_two_sided_evidence:
            review_reasons.append("insufficient_two_sided_region_evidence")
        if row_coactivity >= 0.45:
            review_reasons.append("horizontal_band_alignment_ambiguous")
        if gutter_ink_pixels:
            review_reasons.append("ink_in_gutter_preserved")
        if gutter_ink_ratio > 0.02:
            review_reasons.append("substantial_ink_in_gutter")

        strong_candidate = (
            gutter_width >= minimum_gutter_width
            and blank_ratio >= 0.90
            and valid_two_sided_evidence
            and row_coactivity < 0.45
            and gutter_ink_ratio <= 0.02
        )
        score = (
            gutter_width * blank_ratio * min(side_coverage) * (1.0 - row_coactivity)
        )
        candidates.append({
            "bbox": [int(start), 0, int(end), int(height)],
            "width_px": int(gutter_width),
            "blank_vertical_bins_ratio": round(blank_ratio, 4),
            "side_vertical_coverage": [round(value, 4) for value in side_coverage],
            "row_coactivity_ratio": round(row_coactivity, 4),
            "ink_pixels_in_gutter": gutter_ink_pixels,
            "ink_ratio_in_gutter": round(gutter_ink_ratio, 6),
            "score": round(float(score), 4),
            "strong_candidate": bool(strong_candidate),
            "review_required": bool(review_reasons),
            "review_reasons": review_reasons,
        })

    # Conservative fallback for a broad corridor containing scattered
    # marginalia. The relaxed pass may only mark the page for review; it never
    # creates a strong candidate and cannot split the page automatically.
    if not candidates:
        relaxed_bins = min(4, max(1, int(round(vertical_bins / 6))))
        relaxed_low_columns = (
            active_by_bin.mean(axis=0) <= (relaxed_bins / vertical_bins + 1e-9)
        )
        relaxed_runs = _candidate_runs(
            relaxed_low_columns, width, minimum_candidate_width
        )
        minimum_review_gutter_width = max(
            2 * minimum_gutter_width, int(round(width * 0.04))
        )
        for start, end in relaxed_runs:
            gutter_width = end - start
            if gutter_width < minimum_review_gutter_width:
                continue

            gutter_ink = ink[:, start:end]
            blank_bins = []
            for y0, y1 in zip(y_edges[:-1], y_edges[1:]):
                pixels_in_bin = int(gutter_ink[y0:y1].sum())
                allowed_sparse_ink = max(2, int(gutter_width * (y1 - y0) * 0.0005))
                blank_bins.append(pixels_in_bin <= allowed_sparse_ink)
            blank_ratio = float(np.mean(blank_bins))
            gutter_ink_pixels = int(gutter_ink.sum())
            gutter_ink_ratio = float(gutter_ink_pixels / max(1, gutter_ink.size))

            left_side = ink[:, :start]
            right_side = ink[:, end:]
            side_coverage = []
            active_rows = []
            for side in (left_side, right_side):
                per_bin_counts = np.asarray([
                    int(side[y0:y1].sum())
                    for y0, y1 in zip(y_edges[:-1], y_edges[1:])
                ])
                minimum_region_ink = max(
                    10, int(side.shape[1] * (height / vertical_bins) * 0.001)
                )
                side_coverage.append(float(np.mean(per_bin_counts >= minimum_region_ink)))
                active_rows.append(side.sum(axis=1) >= 3)

            minimum_side_width = min(start, width - end)
            valid_two_sided_evidence = (
                minimum_side_width >= int(round(width * 0.20))
                and min(side_coverage) >= 0.65
                and min(float(left_side.mean()), float(right_side.mean())) >= 0.001
            )
            simultaneous_rows = int(
                np.logical_and(active_rows[0], active_rows[1]).sum()
            )
            overlap_denominator = max(
                1, min(int(active_rows[0].sum()), int(active_rows[1].sum()))
            )
            row_coactivity = float(simultaneous_rows / overlap_denominator)

            # Only a wide, two-sided corridor with visible ink interruptions
            # and aligned rows is sufficient to warn. Clean gaps are left to
            # the strict pass; ordinary word spacing is not promoted.
            if (
                valid_two_sided_evidence
                and 0.35 <= blank_ratio < 0.90
                and gutter_ink_ratio > 0.02
                and row_coactivity >= 0.45
            ):
                reasons = [
                    "gutter_not_continuously_clear",
                    "horizontal_band_alignment_ambiguous",
                    "substantial_ink_in_gutter",
                    "relaxed_corridor_requires_review",
                ]
                candidates.append({
                    "bbox": [int(start), 0, int(end), int(height)],
                    "width_px": int(gutter_width),
                    "blank_vertical_bins_ratio": round(blank_ratio, 4),
                    "side_vertical_coverage": [
                        round(value, 4) for value in side_coverage
                    ],
                    "row_coactivity_ratio": round(row_coactivity, 4),
                    "ink_pixels_in_gutter": gutter_ink_pixels,
                    "ink_ratio_in_gutter": round(gutter_ink_ratio, 6),
                    "score": 0.0,
                    "strong_candidate": False,
                    "review_required": True,
                    "review_reasons": reasons,
                })

    # Relative-density fallback for a central corridor containing dispersed marginalia.
    # This is deliberately review-only: it must never create a strong candidate
    # or authorize an automatic split.
    if not candidates:
        density_by_column = ink.mean(axis=0)
        density_prefix = np.concatenate((
            np.asarray([0.0], dtype=np.float64),
            np.cumsum(density_by_column, dtype=np.float64),
        ))
        active_fraction_by_column = active_by_bin.mean(axis=0)
        active_prefix = np.concatenate((
            np.asarray([0.0], dtype=np.float64),
            np.cumsum(active_fraction_by_column, dtype=np.float64),
        ))
        adjacent_width = max(2, int(round(width * 0.02)))
        minimum_density_width = max(
            minimum_candidate_width,
            int(round(width * 0.04)),
        )
        maximum_density_width = max(
            minimum_density_width,
            int(round(width * 0.08)),
        )
        best_relative_candidate: dict[str, Any] | None = None

        for candidate_width in range(
            minimum_density_width, maximum_density_width + 1, 2
        ):
            start_min = int(round(width * 0.35))
            start_max = int(round(width * 0.65)) - candidate_width
            for start in range(start_min, start_max + 1, 2):
                end = start + candidate_width
                center = (start + end) / 2.0
                if not width * 0.40 <= center <= width * 0.60:
                    continue

                central_density = float(
                    (density_prefix[end] - density_prefix[start])
                    / candidate_width
                )
                left_start = max(0, start - adjacent_width)
                right_end = min(width, end + adjacent_width)
                left_density = float(
                    (density_prefix[start] - density_prefix[left_start])
                    / max(1, start - left_start)
                )
                right_density = float(
                    (density_prefix[right_end] - density_prefix[end])
                    / max(1, right_end - end)
                )
                adjacent_density_floor = min(left_density, right_density)
                if adjacent_density_floor <= 0.001:
                    continue

                relative_density_ratio = (
                    central_density / adjacent_density_floor
                )
                central_active_ratio = float(
                    (active_prefix[end] - active_prefix[start])
                    / candidate_width
                )

                # The central band must remain a density valley despite
                # annotations, and its ink must be vertically dispersed.
                if relative_density_ratio > 0.50 or central_active_ratio < 0.15:
                    continue

                score = (
                    (1.0 - relative_density_ratio) * central_active_ratio
                )
                item = {
                    "start": int(start),
                    "end": int(end),
                    "width_px": int(candidate_width),
                    "central_density": central_density,
                    "adjacent_density": [
                        left_density,
                        right_density,
                    ],
                    "relative_density_ratio": relative_density_ratio,
                    "central_active_ratio": central_active_ratio,
                    "score": float(score),
                }
                if (
                    best_relative_candidate is None
                    or item["score"] > best_relative_candidate["score"]
                ):
                    best_relative_candidate = item

        if best_relative_candidate is not None:
            start = best_relative_candidate["start"]
            end = best_relative_candidate["end"]
            candidate_width = end - start
            gutter_ink = ink[:, start:end]
            blank_bins = []
            for y0, y1 in zip(y_edges[:-1], y_edges[1:]):
                pixels_in_bin = int(gutter_ink[y0:y1].sum())
                allowed_sparse_ink = max(
                    2, int(candidate_width * (y1 - y0) * 0.0005)
                )
                blank_bins.append(pixels_in_bin <= allowed_sparse_ink)
            blank_ratio = float(np.mean(blank_bins))

            left_side = ink[:, :start]
            right_side = ink[:, end:]
            side_coverage = []
            active_rows = []
            for side in (left_side, right_side):
                per_bin_counts = np.asarray([
                    int(side[y0:y1].sum())
                    for y0, y1 in zip(y_edges[:-1], y_edges[1:])
                ])
                minimum_region_ink = max(
                    10, int(side.shape[1] * (height / vertical_bins) * 0.001)
                )
                side_coverage.append(float(
                    np.mean(per_bin_counts >= minimum_region_ink)
                ))
                active_rows.append(side.sum(axis=1) >= 3)

            minimum_side_width = min(start, width - end)
            valid_two_sided_evidence = (
                minimum_side_width >= int(round(width * 0.20))
                and min(side_coverage) >= 0.65
                and min(float(left_side.mean()), float(right_side.mean())) >= 0.001
            )
            simultaneous_rows = int(
                np.logical_and(active_rows[0], active_rows[1]).sum()
            )
            overlap_denominator = max(
                1, min(int(active_rows[0].sum()), int(active_rows[1].sum()))
            )
            row_coactivity = float(simultaneous_rows / overlap_denominator)

            if valid_two_sided_evidence and row_coactivity >= 0.45:
                gutter_ink_pixels = int(gutter_ink.sum())
                gutter_ink_ratio = float(
                    gutter_ink_pixels / max(1, gutter_ink.size)
                )
                reasons = [
                    "central_relative_density_valley",
                    "relative_density_corridor_requires_review",
                    "horizontal_band_alignment_ambiguous",
                ]
                if blank_ratio < 0.90:
                    reasons.append("gutter_not_continuously_clear")
                if gutter_ink_pixels:
                    reasons.append("ink_in_gutter_preserved")
                if gutter_ink_ratio > 0.02:
                    reasons.append("substantial_ink_in_gutter")

                candidates.append({
                    "bbox": [int(start), 0, int(end), int(height)],
                    "width_px": int(candidate_width),
                    "blank_vertical_bins_ratio": round(blank_ratio, 4),
                    "side_vertical_coverage": [
                        round(value, 4) for value in side_coverage
                    ],
                    "row_coactivity_ratio": round(row_coactivity, 4),
                    "ink_pixels_in_gutter": gutter_ink_pixels,
                    "ink_ratio_in_gutter": round(gutter_ink_ratio, 6),
                    "relative_density_ratio": round(
                        best_relative_candidate["relative_density_ratio"], 4
                    ),
                    "central_active_ratio": round(
                        best_relative_candidate["central_active_ratio"], 4
                    ),
                    "adjacent_ink_density": [
                        round(value, 4)
                        for value in best_relative_candidate["adjacent_density"]
                    ],
                    "score": round(float(best_relative_candidate["score"]), 4),
                    "strong_candidate": False,
                    "review_required": True,
                    "review_reasons": reasons,
                })

    strong_candidates = sorted(
        (item for item in candidates if item["strong_candidate"]),
        key=lambda item: item["score"],
        reverse=True,
    )
    selected_gutter: dict[str, Any] | None = None
    if len(strong_candidates) == 1:
        selected_gutter = strong_candidates[0]
        start, end = selected_gutter["bbox"][0], selected_gutter["bbox"][2]
        split_x = (start + end) // 2
        regions = [
            {
                "column_id": "column_1",
                "bbox": [0, 0, int(split_x), int(height)],
                "ink_pixels": int(ink[:, :split_x].sum()),
            },
            {
                "column_id": "column_2",
                "bbox": [int(split_x), 0, int(width), int(height)],
                "ink_pixels": int(ink[:, split_x:].sum()),
            },
        ]
        status = "split_detected"
        reason = None
        review_required = bool(selected_gutter["review_required"])
        review_reasons = list(selected_gutter["review_reasons"])
    elif len(strong_candidates) > 1:
        regions = [full_region]
        status = "needs_review"
        reason = "multiple_column_gutters_not_yet_supported"
        review_required = True
        review_reasons = [reason]
    elif candidates:
        regions = [full_region]
        status = "needs_review"
        reason = "gutter_candidate_is_ambiguous"
        review_required = True
        review_reasons = sorted({
            reason for candidate in candidates for reason in candidate["review_reasons"]
        }) or [reason]
    else:
        regions = [full_region]
        status = "single_column"
        reason = "no_sustained_internal_gutter"
        review_required = False
        review_reasons = []

    assigned_ink_pixels = sum(int(region["ink_pixels"]) for region in regions)
    source_hash_after = _sha256_array(source)
    source_preserved = (
        source_hash_before == source_hash_after
        and assigned_ink_pixels == ink_pixels
    )
    return {
        "status": status,
        "reason": reason,
        "review_required": review_required,
        "review_reasons": review_reasons,
        "regions": regions,
        "candidates": candidates,
        "selected_gutter": selected_gutter,
        "source_shape": [int(height), int(width)],
        "source_dtype": str(source.dtype),
        "source_sha256": source_hash_before,
        "source_sha256_after": source_hash_after,
        "source_ink_pixels": ink_pixels,
        "assigned_ink_pixels": assigned_ink_pixels,
        "source_preserved": bool(source_preserved),
        "ruleset": "REG-01-draft-0.1",
    }
