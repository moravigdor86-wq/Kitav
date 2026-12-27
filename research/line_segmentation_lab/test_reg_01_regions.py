# -*- coding: utf-8 -*-
"""Isolated synthetic tests for REG-01; no OCR or product integration."""
from __future__ import annotations

import hashlib

import numpy as np
from pathlib import Path
from PIL import Image

from research.line_segmentation_lab.reg_01_regions import detect_page_regions


def _rect(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    height, width = mask.shape
    mask[max(0, y0):min(height, y1), max(0, x0):min(width, x1)] = 1


def _glyph_line(mask: np.ndarray, positions: list[int], y: int, glyph_height: int = 22) -> None:
    for index, x in enumerate(positions):
        _rect(mask, x, y, x + 4, y + glyph_height)
        if index % 2 == 0:
            _rect(mask, x + 4, y + 3, x + 11, y + 7)
        else:
            _rect(mask, x + 4, y + glyph_height - 7, x + 10, y + glyph_height - 3)


def _single_column(seed: int = 22) -> np.ndarray:
    mask = np.zeros((900, 1200), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    for y in range(70, 830, 60):
        positions: list[int] = []
        x = 65
        for _word in range(4):
            for _glyph in range(4):
                positions.append(int(x + rng.integers(-1, 2)))
                x += int(rng.integers(23, 37))
            x += int(rng.integers(48, 90))
        _glyph_line(mask, positions, y)
    return mask


def _two_columns(seed: int = 33, right_y_offset: int = 20) -> np.ndarray:
    mask = np.zeros((900, 1200), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    for y in range(70, 830, 60):
        positions: list[int] = []
        x = 55
        for _word in range(3):
            for _glyph in range(4):
                positions.append(x)
                x += int(rng.integers(24, 35))
            x += int(rng.integers(30, 58))
        _glyph_line(mask, positions, y)
    for y in range(70 + right_y_offset, 830 + right_y_offset, 60):
        positions = []
        x = 690
        for _word in range(3):
            for _glyph in range(4):
                positions.append(x)
                x += int(rng.integers(24, 35))
            x += int(rng.integers(30, 58))
        _glyph_line(mask, positions, y)
    return mask


def _narrow_two_columns(gap: int = 32) -> np.ndarray:
    mask = np.zeros((900, 1200), dtype=np.uint8)
    left_positions = [65 + 26 * index for index in range(19)]
    right_start = 65 + 26 * 18 + 11 + gap
    right_positions = [right_start + 26 * index for index in range(19)]
    for y in range(70, 830, 60):
        _glyph_line(mask, left_positions, y)
        _glyph_line(mask, right_positions, y + 20)
    return mask


def _aligned_wide_word_gap(seed: int = 2) -> np.ndarray:
    mask = np.zeros((900, 1200), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    for y in range(70, 830, 60):
        positions: list[int] = []
        x = 50
        for _glyph in range(30):
            if x > 500:
                x = 710
            positions.append(x)
            x += int(rng.integers(25, 34))
        _glyph_line(mask, positions, y)
    return mask


def _assert_full_ink_accounting(mask: np.ndarray, result: dict) -> None:
    assert result["source_preserved"] is True
    assert result["source_sha256"] == result["source_sha256_after"]
    assert result["source_ink_pixels"] == int((mask > 0).sum())
    assert result["assigned_ink_pixels"] == result["source_ink_pixels"]
    assert sum(region["ink_pixels"] for region in result["regions"]) == result["source_ink_pixels"]


def test_single_column_with_variable_word_gaps_is_not_split():
    mask = _single_column()
    result = detect_page_regions(mask, glyph_height_px=22)
    assert result["status"] == "single_column"
    assert result["review_required"] is False
    assert len(result["regions"]) == 1
    _assert_full_ink_accounting(mask, result)


def test_two_clear_columns_are_detected_as_two_non_overlapping_regions():
    mask = _two_columns()
    result = detect_page_regions(mask, glyph_height_px=22)
    assert result["status"] == "split_detected"
    assert len(result["regions"]) == 2
    first, second = result["regions"]
    assert first["bbox"][0:3:2] == [0, second["bbox"][0]]
    assert second["bbox"][2] == mask.shape[1]
    assert first["bbox"][2] == second["bbox"][0]
    assert result["selected_gutter"]["width_px"] >= 33
    _assert_full_ink_accounting(mask, result)


def test_aligned_two_column_rows_are_reviewed_without_a_forced_split():
    mask = _two_columns(right_y_offset=0)
    before = mask.copy()
    result = detect_page_regions(mask, glyph_height_px=22)
    assert result["status"] == "needs_review"
    assert result["review_required"] is True
    assert result["regions"][0]["column_id"] == "full_page"
    assert "horizontal_band_alignment_ambiguous" in result["review_reasons"]
    assert np.array_equal(mask, before)
    _assert_full_ink_accounting(mask, result)


def test_normal_word_gaps_and_a_short_scratch_do_not_create_columns():
    mask = _single_column()
    _rect(mask, 596, 395, 599, 430)
    before = mask.copy()
    result = detect_page_regions(mask, glyph_height_px=22)
    assert result["status"] == "single_column"
    assert len(result["regions"]) == 1
    assert np.array_equal(mask, before)
    _assert_full_ink_accounting(mask, result)


def test_narrow_possible_gutter_is_sent_to_review_without_a_forced_split():
    mask = _narrow_two_columns(gap=32)
    result = detect_page_regions(mask, glyph_height_px=22)
    assert result["status"] == "needs_review"
    assert result["review_required"] is True
    assert result["regions"][0]["column_id"] == "full_page"
    assert "gutter_too_narrow" in result["review_reasons"]
    _assert_full_ink_accounting(mask, result)


def test_isolated_dot_in_a_true_gutter_does_not_cancel_split_or_disappear():
    mask = _two_columns()
    _rect(mask, 590, 420, 593, 423)
    before = mask.copy()
    result = detect_page_regions(mask, glyph_height_px=22)
    assert result["status"] == "split_detected"
    assert result["review_required"] is True
    assert "ink_in_gutter_preserved" in result["review_reasons"]
    assert result["selected_gutter"]["ink_pixels_in_gutter"] >= 9
    assert np.array_equal(mask, before)
    _assert_full_ink_accounting(mask, result)


def test_aligned_wide_word_gap_is_ambiguous_not_automatically_called_columns():
    mask = _aligned_wide_word_gap()
    result = detect_page_regions(mask, glyph_height_px=22)
    assert result["status"] == "needs_review"
    assert result["review_required"] is True
    assert len(result["regions"]) == 1
    assert "horizontal_band_alignment_ambiguous" in result["review_reasons"]
    _assert_full_ink_accounting(mask, result)


def test_public_cervera_two_column_page_with_marginalia_is_sent_to_review():
    fixture = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "public"
        / "Cervera_Bible_14.jpg"
    )
    source_bytes = fixture.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    assert source_hash == "d372596cadf8a68fb8fe74565309abe89c961bd55c631c8c1fba57ba9766b0eb"

    with Image.open(fixture) as image:
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    # The byte-identical public fixture's global Otsu threshold was recorded as 136.
    mask = np.ascontiguousarray((gray <= 136).astype(np.uint8))
    mask.setflags(write=False)
    source_mask_hash = hashlib.sha256(mask.tobytes(order="C")).hexdigest()

    result = detect_page_regions(mask, glyph_height_px=32, vertical_bins=24)

    assert result["status"] == "needs_review"
    assert result["review_required"] is True
    assert result["regions"][0]["column_id"] == "full_page"
    assert "gutter_not_continuously_clear" in result["review_reasons"]
    assert "horizontal_band_alignment_ambiguous" in result["review_reasons"]
    assert "substantial_ink_in_gutter" in result["review_reasons"]
    assert result["source_preserved"] is True
    assert result["source_sha256"] == source_mask_hash
    assert result["source_sha256_after"] == source_mask_hash
    _assert_full_ink_accounting(mask, result)


def test_detector_rejects_non_2d_and_invalid_parameters():
    with np.testing.assert_raises(ValueError):
        detect_page_regions(np.zeros((50, 50, 3), dtype=np.uint8), glyph_height_px=22)
    with np.testing.assert_raises(ValueError):
        detect_page_regions(np.zeros((100, 100), dtype=np.uint8), glyph_height_px=0)



def _three_columns() -> np.ndarray:
    mask = np.zeros((900, 1200), dtype=np.uint8)
    rng = np.random.default_rng(88)
    for start, offset in ((45, 0), (440, 20), (835, 40)):
        for y in range(70 + offset, 830, 60):
            positions: list[int] = []
            x = start
            for _word in range(2):
                for _glyph in range(5):
                    positions.append(x)
                    x += int(rng.integers(22, 29))
                x += int(rng.integers(30, 45))
            _glyph_line(mask, positions, y)
    return mask


def test_multiple_column_gutters_are_not_resolved_by_arbitrary_two_column_split():
    mask = _three_columns()
    result = detect_page_regions(mask, glyph_height_px=22)
    assert result["status"] == "needs_review"
    assert result["reason"] == "multiple_column_gutters_not_yet_supported"
    assert len(result["regions"]) == 1
    assert len([candidate for candidate in result["candidates"] if candidate["strong_candidate"]]) > 1
    _assert_full_ink_accounting(mask, result)


def test_read_only_source_mask_is_never_mutated_and_hash_is_preserved():
    mask = _two_columns()
    mask.setflags(write=False)
    original_bytes = mask.tobytes(order="C")
    original_hash = hashlib.sha256(original_bytes).hexdigest()

    result = detect_page_regions(mask, glyph_height_px=22)

    assert mask.flags.writeable is False
    assert mask.tobytes(order="C") == original_bytes
    assert hashlib.sha256(mask.tobytes(order="C")).hexdigest() == original_hash
    assert result["source_sha256"] == original_hash
    assert result["source_sha256_after"] == original_hash
    assert result["source_preserved"] is True
    _assert_full_ink_accounting(mask, result)



def _narrow_annotated_two_columns() -> np.ndarray:
    """Synthetic proxy for a 5%-wide annotated gutter at 25% scale."""
    mask = np.zeros((900, 1200), dtype=np.uint8)
    left_positions = [110 + 13 * index for index in range(26)]
    right_positions = [500 + 13 * index for index in range(26)]
    y_edges = np.linspace(0, 900, 25).astype(int)

    for y in range(70, 830, 45):
        _glyph_line(mask, left_positions, y, glyph_height=8)
        _glyph_line(mask, right_positions, y, glyph_height=8)

    # The full 54px corridor has marks in three of 24 bins. Every x-column
    # is therefore nonblank in 3 bins: too noisy for the strict pass, but
    # still eligible for the relaxed review-only pass.
    for bin_index in (2, 6, 10):
        y0 = int(y_edges[bin_index]) + 10
        _rect(mask, 446, y0, 500, y0 + 20)
    return mask


def test_narrow_annotated_gutter_below_six_percent_is_sent_to_review_only():
    mask = _narrow_annotated_two_columns()
    before = mask.copy()
    result = detect_page_regions(mask, glyph_height_px=8, vertical_bins=24)

    assert result["status"] == "needs_review"
    assert result["review_required"] is True
    assert result["regions"][0]["column_id"] == "full_page"
    assert len(result["candidates"]) == 1
    candidate = result["candidates"][0]
    assert candidate["strong_candidate"] is False
    assert candidate["width_px"] >= round(mask.shape[1] * 0.04)
    assert candidate["width_px"] < round(mask.shape[1] * 0.06)
    assert candidate["blank_vertical_bins_ratio"] < 0.90
    assert "relaxed_corridor_requires_review" in result["review_reasons"]
    assert "horizontal_band_alignment_ambiguous" in result["review_reasons"]
    assert np.array_equal(mask, before)
    _assert_full_ink_accounting(mask, result)



def _dense_two_columns_with_vertical_marginalia(
    gap: int = 60,
    annotation_bins: tuple[int, ...] = (0, 4, 8, 12, 16, 20),
) -> np.ndarray:
    """Dense two-column page with handwritten notes spread through its gutter."""
    mask = np.zeros((900, 1200), dtype=np.uint8)
    left_positions = [40 + 20 * index for index in range(23)]
    right_start = 40 + 23 * 20 + gap
    right_positions = [right_start + 20 * index for index in range(23)]

    for row, y in enumerate(range(60, 840, 32)):
        for index, x in enumerate(left_positions):
            _rect(mask, x, y, x + 7, y + 23)
            _rect(mask, x + 4, y + 5, x + 13, y + 10)
            if (index + row) % 3 == 0:
                _rect(mask, x + 2, y + 13, x + 10, y + 18)
        for index, x in enumerate(right_positions):
            row_offset = (row % 2) * 3
            _rect(mask, x, y + row_offset, x + 7, y + 23 + row_offset)
            _rect(mask, x + 4, y + 5 + row_offset, x + 13, y + 10 + row_offset)
            if (index + row) % 3 == 0:
                _rect(
                    mask,
                    x + 2,
                    y + 13 + row_offset,
                    x + 10,
                    y + 18 + row_offset,
                )

    y_edges = np.linspace(0, mask.shape[0], 25).astype(int)
    for bin_index in annotation_bins:
        y0 = int(y_edges[bin_index]) + 5
        _rect(
            mask,
            left_positions[-1] + 5,
            y0,
            right_start - 3,
            y0 + 17,
        )
    return mask


def test_relative_density_valley_with_vertical_marginalia_is_review_only():
    mask = _dense_two_columns_with_vertical_marginalia()
    before = mask.copy()
    result = detect_page_regions(mask, glyph_height_px=23, vertical_bins=24)

    assert result["status"] == "needs_review"
    assert result["review_required"] is True
    assert result["regions"][0]["column_id"] == "full_page"
    assert result["selected_gutter"] is None
    assert len(result["candidates"]) == 1
    candidate = result["candidates"][0]
    assert candidate["strong_candidate"] is False
    assert candidate["review_required"] is True
    assert 0.04 <= candidate["width_px"] / mask.shape[1] <= 0.08
    assert candidate["relative_density_ratio"] <= 0.50
    assert candidate["central_active_ratio"] >= 0.15
    assert "relative_density_corridor_requires_review" in result["review_reasons"]
    assert "central_relative_density_valley" in result["review_reasons"]
    assert np.array_equal(mask, before)
    _assert_full_ink_accounting(mask, result)
