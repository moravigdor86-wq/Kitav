# -*- coding: utf-8 -*-
"""Geometry, validation and evaluation primitives for line segmentation."""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np


def bbox_to_polygon(bbox: Iterable[float]) -> list[list[float]]:
    x0, y0, x1, y1 = [float(v) for v in bbox]
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def normalize_polygon(item: dict[str, Any]) -> list[list[float]]:
    poly = item.get("polygon") or item.get("points")
    if not poly and item.get("bbox"):
        poly = bbox_to_polygon(item["bbox"])
    if not isinstance(poly, list) or len(poly) < 3:
        raise ValueError("לכל שורה דרוש polygon עם לפחות 3 נקודות או bbox תקין")
    result: list[list[float]] = []
    for point in poly:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            raise ValueError("נקודת polygon חייבת להכיל x,y")
        x, y = float(point[0]), float(point[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("נמצאו קואורדינטות שאינן מספר סופי")
        result.append([x, y])
    return result


def polygon_bbox(poly: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def polygon_area(poly: list[list[float]]) -> float:
    total = 0.0
    for i, (x1, y1) in enumerate(poly):
        x2, y2 = poly[(i + 1) % len(poly)]
        total += x1 * y2 - x2 * y1
    return abs(total) * 0.5


def _intersection_area(a: list[list[float]], b: list[list[float]]) -> float:
    """Rasterized polygon intersection in the common bounding rectangle."""
    import cv2

    ax0, ay0, ax1, ay1 = polygon_bbox(a)
    bx0, by0, bx1, by1 = polygon_bbox(b)
    x0, y0 = max(ax0, bx0), max(ay0, by0)
    x1, y1 = min(ax1, bx1), min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    # Clip the work to the intersection of the two boxes; a 1px border keeps
    # the outer polygon edge from falling outside the raster canvas.
    left, top = math.floor(x0), math.floor(y0)
    right, bottom = math.ceil(x1), math.ceil(y1)
    width, height = max(1, right - left + 1), max(1, bottom - top + 1)
    # Cap temporary mask allocations for pathological, page-sized polygons.
    scale = min(1.0, math.sqrt(1_500_000 / float(width * height)))
    mask_w = max(1, int(math.ceil(width * scale)))
    mask_h = max(1, int(math.ceil(height * scale)))
    ma = np.zeros((mask_h, mask_w), dtype=np.uint8)
    mb = np.zeros((mask_h, mask_w), dtype=np.uint8)
    pa = np.rint((np.asarray(a, dtype=np.float64) - [left, top]) * scale).astype(np.int32)
    pb = np.rint((np.asarray(b, dtype=np.float64) - [left, top]) * scale).astype(np.int32)
    cv2.fillPoly(ma, [pa], 1)
    cv2.fillPoly(mb, [pb], 1)
    return float(np.count_nonzero(ma & mb)) / max(scale * scale, 1e-12)


def polygon_iou(a: list[list[float]], b: list[list[float]]) -> float:
    if len(a) == len(b):
        key_a = sorted((round(float(x), 7), round(float(y), 7)) for x, y in a)
        key_b = sorted((round(float(x), 7), round(float(y), 7)) for x, y in b)
        if key_a == key_b:
            return 1.0
    area_a, area_b = polygon_area(a), polygon_area(b)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter = min(area_a, area_b, _intersection_area(a, b))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _hungarian_min(cost: np.ndarray) -> list[tuple[int, int]]:
    """O(n^3) Hungarian assignment for a square cost matrix; no SciPy needed."""
    n, m = cost.shape
    if n != m:
        raise ValueError("Hungarian input must be square")
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int32)
    way = np.zeros(n + 1, dtype=np.int32)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return [(int(p[j] - 1), j - 1) for j in range(1, n + 1) if p[j] != 0]


def match_lines(gt: list[list[list[float]]], pred: list[list[list[float]]], threshold: float = 0.5):
    n, m = len(gt), len(pred)
    if not n or not m:
        return [], np.zeros((n, m), dtype=np.float32)
    ious = np.zeros((n, m), dtype=np.float32)
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            ious[i, j] = polygon_iou(g, p)
    size = max(n, m)
    # Maximization is converted into minimization. Pairs below threshold are
    # deliberately more expensive than a dummy assignment and are discarded.
    reward = np.zeros((size, size), dtype=np.float64)
    reward[:n, :m] = np.where(ious >= threshold, ious, 0.0)
    assignments = _hungarian_min(1.0 - reward)
    pairs = [(i, j, float(ious[i, j])) for i, j in assignments
             if i < n and j < m and ious[i, j] >= threshold]
    return pairs, ious


def _overlap_fraction(intersection_iou: float, area_a: float, area_b: float) -> float:
    if intersection_iou <= 0:
        return 0.0
    inter = intersection_iou * (area_a + area_b) / (1.0 + intersection_iou)
    return inter / area_a if area_a > 0 else 0.0


def _sample_polyline(points: list[list[float]], spacing: float = 5.0) -> np.ndarray:
    samples = []
    for start, end in zip(points, points[1:]):
        a = np.asarray(start, dtype=np.float64)
        b = np.asarray(end, dtype=np.float64)
        length = float(np.linalg.norm(b - a))
        count = max(1, int(math.ceil(length / max(0.5, spacing))))
        for step in range(count):
            t = step / count
            samples.append(a * (1.0 - t) + b * t)
    if points:
        samples.append(np.asarray(points[-1], dtype=np.float64))
    return np.asarray(samples, dtype=np.float64) if samples else np.empty((0, 2), dtype=np.float64)


def _directed_polyline_distance(a: np.ndarray, b: np.ndarray) -> float:
    if not len(a) or not len(b):
        return float("nan")
    total = 0.0
    count = 0
    for start in range(0, len(a), 256):
        chunk = a[start:start + 256]
        d2 = ((chunk[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
        total += float(np.sqrt(d2.min(axis=1)).sum())
        count += len(chunk)
    return total / max(1, count)


def symmetric_baseline_distance(a: list[list[float]], b: list[list[float]]) -> float:
    pa, pb = _sample_polyline(a), _sample_polyline(b)
    if not len(pa) or not len(pb):
        return float("nan")
    return (_directed_polyline_distance(pa, pb) + _directed_polyline_distance(pb, pa)) / 2.0


def evaluate_page(ground_truth: list[dict[str, Any]], predictions: list[dict[str, Any]], thresholds=(0.5, 0.75)) -> dict[str, Any]:
    gt_polys = [normalize_polygon(x) for x in ground_truth]
    pred_polys = [normalize_polygon(x) for x in predictions]
    pairs50, matrix = match_lines(gt_polys, pred_polys, float(thresholds[0]))
    pairs75, _ = match_lines(gt_polys, pred_polys, float(thresholds[1]))
    tp, fp, fn = len(pairs50), len(pred_polys) - len(pairs50), len(gt_polys) - len(pairs50)
    precision = tp / (tp + fp) if tp + fp else (1.0 if not fn else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    gt_areas = [max(1e-9, polygon_area(p)) for p in gt_polys]
    pred_areas = [max(1e-9, polygon_area(p)) for p in pred_polys]
    split_events = []
    for i, area in enumerate(gt_areas):
        related = [j for j in range(len(pred_polys))
                   if _overlap_fraction(float(matrix[i, j]), area, pred_areas[j]) >= 0.20]
        if len(related) >= 2:
            split_events.append({"ground_truth_index": i, "prediction_indices": related})
    merge_events = []
    for j, area in enumerate(pred_areas):
        related = [i for i in range(len(gt_polys))
                   if _overlap_fraction(float(matrix[i, j]), area, gt_areas[i]) >= 0.20]
        if len(related) >= 2:
            merge_events.append({"prediction_index": j, "ground_truth_indices": related})

    baseline_distances = []
    baseline_pairs = []
    for i, j, _score in pairs50:
        gt_base = ground_truth[i].get("baseline")
        pred_base = predictions[j].get("baseline")
        if isinstance(gt_base, list) and len(gt_base) >= 2 and isinstance(pred_base, list) and len(pred_base) >= 2:
            distance = symmetric_baseline_distance(gt_base, pred_base)
            if math.isfinite(distance):
                baseline_distances.append(distance)
                baseline_pairs.append({"ground_truth_index": i, "prediction_index": j, "distance_px": round(distance, 4)})

    baseline_heights = [
        polygon_bbox(gt_polys[i])[3] - polygon_bbox(gt_polys[i])[1]
        for i, j, _score in pairs50
        if isinstance(ground_truth[i].get("baseline"), list)
        and isinstance(predictions[j].get("baseline"), list)
        and len(ground_truth[i].get("baseline", [])) >= 2
        and len(predictions[j].get("baseline", [])) >= 2
    ]
    baseline_mean = float(np.mean(baseline_distances)) if baseline_distances else None
    baseline_height_mean = float(np.mean(baseline_heights)) if baseline_heights else None
    baseline_normalized = (round(baseline_mean / max(1.0, baseline_height_mean), 6)
                           if baseline_mean is not None and baseline_height_mean is not None else None)

    return {
        "ground_truth_lines": len(gt_polys), "predicted_lines": len(pred_polys),
        "true_positives_iou50": tp, "false_positives_iou50": fp,
        "false_negatives_iou50": fn,
        "precision_iou50": round(precision, 6), "recall_iou50": round(recall, 6),
        "f1_iou50": round(f1, 6), "matched_iou50": round(float(np.mean([p[2] for p in pairs50])) if pairs50 else 0.0, 6),
        "true_positives_iou75": len(pairs75),
        "f1_iou75": round((2 * len(pairs75) / (len(gt_polys) + len(pred_polys))) if gt_polys or pred_polys else 1.0, 6),
        "line_count_delta": len(pred_polys) - len(gt_polys),
        "split_events": split_events, "merge_events": merge_events,
        "split_count": len(split_events), "merge_count": len(merge_events),
        "baseline_distance_px_mean": round(float(np.mean(baseline_distances)), 4) if baseline_distances else None,
        "baseline_distance_normalized_by_line_height": baseline_normalized,
        "baseline_pairs_measured": len(baseline_distances), "baseline_matches": baseline_pairs,
        "matches": [{"ground_truth_index": i, "prediction_index": j, "iou": round(score, 6)} for i, j, score in pairs50],
        "unmatched_ground_truth_indices": sorted(set(range(len(gt_polys))) - {i for i, _, _ in pairs50}),
        "unmatched_prediction_indices": sorted(set(range(len(pred_polys))) - {j for _, j, _ in pairs50}),
    }


def validate_annotation(annotation: dict[str, Any], width: int, height: int) -> list[str]:
    errors: list[str] = []
    if annotation.get("schema_version") != "1.0":
        errors.append("schema_version חייב להיות 1.0")
    if annotation.get("annotation_status") not in {"unannotated", "needs_review", "ground_truth"}:
        errors.append("annotation_status אינו ערך מוכר")
    if annotation.get("coordinate_space") != "source_image_pixels":
        errors.append("coordinate_space חייב להיות source_image_pixels")
    image_meta = annotation.get("image", {})
    if image_meta.get("width") != width or image_meta.get("height") != height:
        errors.append(f"מידות הסימון ({image_meta.get('width')}x{image_meta.get('height')}) אינן תואמות לתמונה ({width}x{height})")
    lines = annotation.get("lines", [])
    if annotation.get("annotation_status") == "ground_truth" and not lines:
        errors.append("סימון ground_truth חייב לכלול לפחות שורה אחת")
    seen = set()
    for index, line in enumerate(lines):
        line_id = str(line.get("id", ""))
        if not line_id:
            errors.append(f"שורה {index + 1}: חסר id")
        if line_id in seen:
            errors.append(f"שורה {index + 1}: id כפול {line_id}")
        seen.add(line_id)
        try:
            poly = normalize_polygon(line)
            if polygon_area(poly) <= 0:
                errors.append(f"שורה {index + 1}: שטח polygon אפס")
            for x, y in poly:
                if x < -1 or y < -1 or x > width + 1 or y > height + 1:
                    errors.append(f"שורה {index + 1}: נקודה מחוץ לגבולות התמונה")
                    break
        except Exception as exc:
            errors.append(f"שורה {index + 1}: {exc}")
        baseline = line.get("baseline")
        if baseline is not None:
            if not isinstance(baseline, list) or len(baseline) < 2:
                errors.append(f"שורה {index + 1}: baseline חייב לכלול לפחות 2 נקודות")
            else:
                for point in baseline:
                    try:
                        x, y = float(point[0]), float(point[1])
                        if not (math.isfinite(x) and math.isfinite(y)) or x < -1 or y < -1 or x > width + 1 or y > height + 1:
                            errors.append(f"שורה {index + 1}: נקודת baseline מחוץ לגבולות התמונה או אינה תקינה")
                            break
                    except Exception:
                        errors.append(f"שורה {index + 1}: נקודת baseline לא תקינה")
                        break
    return errors
