# -*- coding: utf-8 -*-
"""Research-only RTL path selector shared by line-segmentation lab revisions.

This module deliberately lives outside kitav_engine: legacy research labs must
not depend on a missing or experimental component from the product package.
"""
from __future__ import annotations

from statistics import median
from typing import Any


def _best_rtl_sequence(
    nodes: list[dict[str, Any]],
    glyph_h: float,
    blocked_edges: list[tuple[int, int]] | None = None,
) -> tuple[list[int], float, dict[str, Any]]:
    """Find the longest smooth right-to-left path without using truth labels.

    Returned indices refer to the original nodes list. Edges are accepted only
    when their horizontal gap and local vertical drift are plausible.
    """
    count = len(nodes)
    if count == 0:
        return [], 0.0, {
            "edges_tested": 0,
            "states": 0,
            "path_length": 0,
            "expected_gap_px": None,
            "max_gap_px": None,
        }

    glyph_h = max(1.0, float(glyph_h))
    xs = [float(node["x"]) for node in nodes]
    unique_x = sorted(set(xs), reverse=True)
    horizontal_gaps = [
        unique_x[index] - unique_x[index + 1]
        for index in range(len(unique_x) - 1)
        if unique_x[index] > unique_x[index + 1]
    ]
    expected_gap = float(median(horizontal_gaps)) if horizontal_gaps else glyph_h
    max_gap = max(glyph_h * 3.75, expected_gap * 1.35)

    blocked = set()
    for edge in blocked_edges or []:
        if isinstance(edge, (tuple, list)) and len(edge) >= 2:
            blocked.add((int(edge[0]), int(edge[1])))

    order = sorted(range(count), key=lambda index: (-xs[index], index))
    best_count = [1] * count
    best_score = [1.0] * count
    previous: list[int | None] = [None] * count
    edges_tested = 0

    for position, right_index in enumerate(order):
        right = nodes[right_index]
        right_x = float(right["x"])
        right_y = float(right["y"])
        for left_position in range(position):
            left_index = order[left_position]
            left = nodes[left_index]
            dx = float(left["x"]) - right_x
            if dx <= 0.0 or dx > max_gap:
                continue

            left_id = int(left.get("shape_id", left_index))
            right_id = int(right.get("shape_id", right_index))
            if (left_index, right_index) in blocked or (left_id, right_id) in blocked:
                continue

            dy = right_y - float(left["y"])
            local_height = max(
                glyph_h,
                float(left.get("height", glyph_h)),
                float(right.get("height", glyph_h)),
            )
            allowed_drift = max(glyph_h * 0.9, dx * 0.58 + local_height * 0.25)
            if abs(dy) > allowed_drift:
                continue

            edges_tested += 1
            gap_cost = abs(dx - expected_gap) / max(expected_gap, 1.0)
            drift_cost = abs(dy) / max(allowed_drift, 1.0)
            edge_score = 1.0 - 0.10 * min(2.0, gap_cost) - 0.15 * drift_cost
            candidate_count = best_count[left_index] + 1
            candidate_score = best_score[left_index] + edge_score

            if (
                candidate_count > best_count[right_index]
                or (
                    candidate_count == best_count[right_index]
                    and candidate_score > best_score[right_index]
                )
            ):
                best_count[right_index] = candidate_count
                best_score[right_index] = candidate_score
                previous[right_index] = left_index

    end_index = max(
        range(count),
        key=lambda index: (best_count[index], best_score[index], -index),
    )
    path: list[int] = []
    current: int | None = end_index
    while current is not None:
        path.append(current)
        current = previous[current]
    path.reverse()

    return path, float(best_score[end_index]), {
        "edges_tested": edges_tested,
        "states": count,
        "path_length": len(path),
        "expected_gap_px": expected_gap,
        "max_gap_px": max_gap,
    }
