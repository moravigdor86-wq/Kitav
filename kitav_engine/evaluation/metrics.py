"""Dependency-free metrics for OCR text and line-detection evaluation.

Text metrics operate on NFC-normalized Unicode. Whitespace runs are collapsed
to one space. Niqqud, punctuation, final-letter forms, and spelling are kept.
Line matching uses axis-aligned bounding-box IoU, not pixel-mask F1.
"""
from __future__ import annotations

import math
import unicodedata
from collections.abc import Sequence
from typing import Any


def edit_distance(reference: Sequence[Any], prediction: Sequence[Any]) -> int:
    """Levenshtein edit distance with O(min(n, m)) memory."""
    left = list(reference)
    right = list(prediction)
    if len(right) > len(left):
        left, right = right, left

    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, 1):
        current = [i]
        for j, right_item in enumerate(right, 1):
            substitution = previous[j - 1] + (left_item != right_item)
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            current.append(min(substitution, insertion, deletion))
        previous = current
    return int(previous[-1])


def normalize_text(value: str, *, ignore_whitespace: bool = False) -> str:
    """Apply conservative Unicode and whitespace normalization; preserve Hebrew marks."""
    if not isinstance(value, str):
        raise TypeError("OCR text must be a string")
    normalized = unicodedata.normalize("NFC", value)
    normalized = " ".join(normalized.split())
    return normalized.replace(" ", "") if ignore_whitespace else normalized


def _error_rate(reference_units: Sequence[Any], prediction_units: Sequence[Any]) -> dict[str, Any]:
    distance = edit_distance(reference_units, prediction_units)
    reference_count = len(reference_units)
    prediction_count = len(prediction_units)
    if reference_count == 0:
        return {
            "rate": None,
            "edits": distance,
            "reference_units": reference_count,
            "prediction_units": prediction_count,
            "defined": False,
            "reason": "empty_reference",
        }
    return {
        "rate": distance / reference_count,
        "edits": distance,
        "reference_units": reference_count,
        "prediction_units": prediction_count,
        "defined": True,
        "reason": None,
    }


def character_error_rate(
    reference: str,
    prediction: str,
    *,
    ignore_whitespace: bool = False,
) -> dict[str, Any]:
    """Return character-level Levenshtein error rate (not accuracy)."""
    ref = normalize_text(reference, ignore_whitespace=ignore_whitespace)
    hyp = normalize_text(prediction, ignore_whitespace=ignore_whitespace)
    return _error_rate(list(ref), list(hyp))


def word_error_rate(reference: str, prediction: str) -> dict[str, Any]:
    """Return word-level Levenshtein error rate after NFC and whitespace normalization."""
    ref = normalize_text(reference).split()
    hyp = normalize_text(prediction).split()
    return _error_rate(ref, hyp)


def _box(line: Any) -> tuple[float, float, float, float]:
    """Read [x0,y0,x1,y1] or derive an axis-aligned box from polygon points."""
    value = line
    if isinstance(line, dict):
        if line.get("bbox") is not None:
            value = line["bbox"]
        elif line.get("polygon") is not None:
            value = line["polygon"]
        else:
            raise ValueError("each line needs bbox or polygon")

    if not isinstance(value, (list, tuple)):
        raise TypeError("line geometry must be a bbox or polygon")

    if len(value) == 4 and all(isinstance(x, (int, float)) for x in value):
        x0, y0, x1, y1 = (float(x) for x in value)
    else:
        points: list[tuple[float, float]] = []
        for point in value:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                raise ValueError("polygon points must contain x and y")
            points.append((float(point[0]), float(point[1])))
        if len(points) < 3:
            raise ValueError("a polygon needs at least three points")
        x0 = min(point[0] for point in points)
        y0 = min(point[1] for point in points)
        x1 = max(point[0] for point in points)
        y1 = max(point[1] for point in points)

    if not all(math.isfinite(x) for x in (x0, y0, x1, y1)):
        raise ValueError("line coordinates must be finite")
    if x1 <= x0 or y1 <= y0:
        raise ValueError("line boxes must have positive width and height")
    return x0, y0, x1, y1


def bbox_iou(left: Any, right: Any) -> float:
    """Intersection-over-union for two line boxes or polygons' bounding boxes."""
    ax0, ay0, ax1, ay1 = _box(left)
    bx0, by0, bx1, by1 = _box(right)
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def line_detection_metrics(
    reference_lines: Sequence[Any],
    predicted_lines: Sequence[Any],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Match detected lines to reference lines at a bbox-IoU threshold.

    The augmenting-path matcher maximizes the number of accepted matches. A
    simple greedy pairing can lose a valid match when one prediction overlaps
    multiple reference lines.
    """
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be greater than 0 and at most 1")

    references = [_box(line) for line in reference_lines]
    predictions = [_box(line) for line in predicted_lines]
    adjacency: list[list[tuple[int, float]]] = []
    for ref_box in references:
        edges = []
        for pred_index, pred_box in enumerate(predictions):
            score = bbox_iou(ref_box, pred_box)
            if score >= iou_threshold:
                edges.append((pred_index, score))
        edges.sort(key=lambda item: (-item[1], item[0]))
        adjacency.append(edges)

    matched_prediction: dict[int, int] = {}

    def assign(ref_index: int, visited: set[int]) -> bool:
        for pred_index, _score in adjacency[ref_index]:
            if pred_index in visited:
                continue
            visited.add(pred_index)
            previous_ref = matched_prediction.get(pred_index)
            if previous_ref is None or assign(previous_ref, visited):
                matched_prediction[pred_index] = ref_index
                return True
        return False

    for ref_index in range(len(references)):
        assign(ref_index, set())

    pairs = []
    for pred_index, ref_index in sorted(matched_prediction.items(), key=lambda item: item[1]):
        pairs.append({
            "reference_index": ref_index,
            "prediction_index": pred_index,
            "bbox_iou": bbox_iou(references[ref_index], predictions[pred_index]),
        })

    true_positive = len(pairs)
    false_positive = len(predictions) - true_positive
    false_negative = len(references) - true_positive
    precision = (
        true_positive / len(predictions)
        if predictions else (1.0 if not references else 0.0)
    )
    recall = (
        true_positive / len(references)
        if references else (1.0 if not predictions else 0.0)
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "method": "maximum_cardinality_matching_by_axis_aligned_bbox_iou",
        "iou_threshold": iou_threshold,
        "reference_lines": len(references),
        "predicted_lines": len(predictions),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matches": pairs,
        "note": "This is line-detection F1 from bounding boxes, not pixel-level segmentation F1.",
    }


def reading_order_metrics(
    reference_lines: Sequence[Any],
    predicted_lines: Sequence[Any],
    matches: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Measure pairwise reading-order agreement among geometrically matched lines."""
    matched: list[tuple[float, float]] = []

    def order_value(line: Any, fallback: int, keys: tuple[str, ...]) -> float:
        if isinstance(line, dict):
            for key in keys:
                value = line.get(key)
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    return float(value)
        return float(fallback)

    for pair in matches:
        try:
            reference_index = int(pair["reference_index"])
            prediction_index = int(pair["prediction_index"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= reference_index < len(reference_lines)
                and 0 <= prediction_index < len(predicted_lines)):
            continue
        reference_order = order_value(
            reference_lines[reference_index], reference_index, ("reading_order", "order", "index")
        )
        prediction_order = order_value(
            predicted_lines[prediction_index], prediction_index, ("reading_order", "order", "index")
        )
        matched.append((reference_order, prediction_order))

    concordant = discordant = predicted_ties = reference_ties = 0
    for left_index in range(len(matched)):
        ref_left, pred_left = matched[left_index]
        for right_index in range(left_index + 1, len(matched)):
            ref_right, pred_right = matched[right_index]
            if ref_left == ref_right:
                reference_ties += 1
                continue
            reference_sign = -1 if ref_left < ref_right else 1
            if pred_left == pred_right:
                predicted_ties += 1
                continue
            prediction_sign = -1 if pred_left < pred_right else 1
            if reference_sign == prediction_sign:
                concordant += 1
            else:
                discordant += 1

    # A predicted tie is a failure to establish the expected relative order,
    # so it remains in the denominator. Ties in the human reference are excluded.
    comparable = concordant + discordant + predicted_ties
    return {
        "status": "evaluated" if comparable else "not_available",
        "matched_lines": len(matched),
        "concordant_pairs": concordant,
        "discordant_pairs": discordant,
        "predicted_ties": predicted_ties,
        "reference_ties": reference_ties,
        "comparable_pairs": comparable,
        "accuracy": concordant / comparable if comparable else None,
        "method": "pairwise_order_concordance_among_bbox_iou_matched_lines",
        "note": "This metric measures reading order only among geometrically matched lines; predicted ties count as incorrect pairs, while reference ties are excluded. It does not measure line-detection F1.",
    }


def evaluate_document_payloads(
    reference: dict[str, Any],
    prediction: dict[str, Any],
    *,
    iou_threshold: float = 0.5,
    ignore_whitespace: bool = False,
) -> dict[str, Any]:
    """Compare two local JSON payloads without copying their text into the report."""
    if not isinstance(reference, dict) or not isinstance(prediction, dict):
        raise TypeError("reference and prediction must be JSON objects")
    reference_text = reference.get("text")
    prediction_text = prediction.get("text")
    if not isinstance(reference_text, str) or not isinstance(prediction_text, str):
        raise ValueError("both JSON objects need a string field named 'text'")

    result: dict[str, Any] = {
        "schema": "kitav.evaluation.result.v1",
        "text": {
            "cer": character_error_rate(
                reference_text, prediction_text, ignore_whitespace=ignore_whitespace
            ),
            "wer": word_error_rate(reference_text, prediction_text),
            "normalization": {
                "unicode": "NFC",
                "whitespace": "removed" if ignore_whitespace else "collapsed_to_single_spaces",
                "niqqud_and_punctuation": "preserved",
            },
        },
    }

    if "lines" in reference and "lines" in prediction:
        line_metrics = line_detection_metrics(
            reference["lines"], prediction["lines"], iou_threshold=iou_threshold
        )
        line_metrics["reading_order"] = reading_order_metrics(
            reference["lines"], prediction["lines"], line_metrics["matches"]
        )
        result["line_detection"] = line_metrics
    else:
        result["line_detection"] = {
            "status": "not_available",
            "reason": "both JSON objects must include a lines array",
        }
    return result
