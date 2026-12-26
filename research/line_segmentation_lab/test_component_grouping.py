# -*- coding: utf-8 -*-
"""Focused tests for the shared research-only RTL path selector."""
from __future__ import annotations

import math

from research.line_segmentation_lab.component_grouping import _best_rtl_sequence


def make_two_rows():
    nodes = []
    shape_id = 0
    for row, baseline in enumerate((130.0, 260.0)):
        for step in range(8):
            x = 900.0 - step * 48.0
            y = baseline + 0.035 * (900.0 - x) + 0.7 * math.sin(step * 0.4)
            nodes.append({
                "shape_id": shape_id,
                "row": row,
                "x": x,
                "y": y,
                "width": 22.0,
                "height": 24.0,
            })
            shape_id += 1
    return list(reversed(nodes))


def test_longest_path_stays_on_one_row_and_indices_match_original_list():
    nodes = make_two_rows()
    indexes, score, diagnostics = _best_rtl_sequence(nodes, 24, [])
    assert len(indexes) == 8
    assert len({nodes[index]["row"] for index in indexes}) == 1
    assert all(
        nodes[indexes[position]]["x"] > nodes[indexes[position + 1]]["x"]
        for position in range(len(indexes) - 1)
    )
    assert score > 1
    assert diagnostics["path_length"] == 8


def test_large_word_gap_breaks_path_into_separate_fragments():
    nodes = []
    for index, x in enumerate([900, 850, 800, 750, 700, 650, 430, 380, 330, 280, 230, 180]):
        nodes.append({
            "shape_id": index,
            "x": float(x),
            "y": 180.0 + 0.03 * (900 - x),
            "width": 20.0,
            "height": 24.0,
        })
    indexes, _, diagnostics = _best_rtl_sequence(nodes, 24, [])
    assert len(indexes) == 6
    assert diagnostics["max_gap_px"] < 220


def test_same_x_or_large_vertical_jump_does_not_create_a_path():
    same_x = [
        {"shape_id": 1, "x": 500.0, "y": 100.0},
        {"shape_id": 2, "x": 500.0, "y": 240.0},
        {"shape_id": 3, "x": 500.0, "y": 380.0},
    ]
    indexes, _, _ = _best_rtl_sequence(same_x, 24, [])
    assert len(indexes) == 1

    vertical_jump = [
        {"shape_id": 1, "x": 600.0, "y": 100.0},
        {"shape_id": 2, "x": 550.0, "y": 230.0},
        {"shape_id": 3, "x": 500.0, "y": 360.0},
    ]
    indexes, _, _ = _best_rtl_sequence(vertical_jump, 24, [])
    assert len(indexes) == 1


def test_empty_input_returns_empty_path_and_zero_diagnostics():
    indexes, score, diagnostics = _best_rtl_sequence([], 24, [])
    assert indexes == []
    assert score == 0.0
    assert diagnostics["path_length"] == 0
