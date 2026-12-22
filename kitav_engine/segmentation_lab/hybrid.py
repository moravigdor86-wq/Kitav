# -*- coding: utf-8 -*-
"""Hybrid, multi-view line segmentation for Kitav research lab.

This module is deliberately independent from OCR readers and optional ML models.
It fuses several image views (adaptive grayscale, Otsu and chromatic ink when
reliably present), estimates line centres from each view, forms a consensus,
and builds locally-shaped line polygons. Its scores describe structural
consistency only; they are not accuracy probabilities.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
from PIL import Image, ImageOps


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    import cv2
    arr = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    return cv2.GaussianBlur(arr, (1, 0), max(0.6, float(sigma))).ravel()


def _estimate_pitch(profile: np.ndarray, glyph_h: int) -> tuple[int | None, float]:
    values = _smooth(profile, max(1.8, min(4.2, glyph_h * 0.28)))
    if values.size < 90 or float(values.max(initial=0)) <= 0:
        return None, 0.0
    centered = values - float(np.mean(values))
    lo = max(12, int(round(glyph_h * 1.5)))
    hi = min(100, int(round(glyph_h * 13)), values.size // 3)
    if hi <= lo + 2:
        return None, 0.0
    scores = []
    for lag in range(lo, hi + 1):
        a, b = centered[:-lag], centered[lag:]
        den = float(np.linalg.norm(a) * np.linalg.norm(b))
        score = float(np.dot(a, b) / den) if den > 1e-9 else 0.0
        scores.append((score, lag))
    # Prefer local peaks; penalize very long multiples that can mimic a line pitch.
    local = []
    for i, pair in enumerate(scores):
        before = scores[i - 1][0] if i else -1.0
        after = scores[i + 1][0] if i + 1 < len(scores) else -1.0
        if pair[0] >= before and pair[0] > after:
            local.append(pair)
    pool = local or scores
    # Score a lag by autocorrelation and by how often it explains short intervals.
    best = max(pool, key=lambda item: (item[0] - max(0, item[1] - glyph_h * 5) * 0.0007, -item[1]))
    return (int(best[1]), round(float(best[0]), 4)) if best[0] >= 0.18 else (None, round(float(best[0]), 4))


def _find_peaks(profile: np.ndarray, pitch: int | None, glyph_h: int) -> tuple[list[int], dict[str, Any]]:
    values = _smooth(profile, max(1.7, min(3.8, glyph_h * 0.25)))
    if not len(values) or float(values.max(initial=0)) <= 0:
        return [], {"peak_count": 0, "threshold": 0.0}
    # Adaptive local threshold prevents paper texture / isolated dots from winning.
    p90 = float(np.percentile(values, 90))
    threshold = max(2.0, p90 * 0.16, float(values.max()) * 0.075)
    margin = max(2, int((pitch or glyph_h * 2.4) * 0.28))
    candidates = [i for i in range(margin, len(values) - margin)
                  if values[i] >= threshold and values[i] >= values[i - 1] and values[i] > values[i + 1]]
    min_dist = max(9, int(round((pitch or glyph_h * 3.0) * 0.66)))
    peaks: list[int] = []
    # Greedy NMS with strength ordering.
    for idx in sorted(candidates, key=lambda i: float(values[i]), reverse=True):
        if all(abs(idx - kept) >= min_dist for kept in peaks):
            peaks.append(idx)
    peaks.sort()
    return peaks, {"peak_count": len(peaks), "threshold": round(threshold, 3), "min_distance": min_dist}


def _dominant_chroma_mask(rgb: np.ndarray) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Find a dominant saturated writing-ink hue, if it is clearly separated.

    This is optional: monochrome pages fall back to grayscale views. The hue
    model is intentionally conservative so yellow paper is not treated as ink.
    """
    import cv2
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    candidates = (sat >= 28) & (val <= 242)
    if int(candidates.sum()) < max(100, int(rgb.shape[0] * rgb.shape[1] * 0.003)):
        return None, {"available": False, "reason": "insufficient_chromatic_pixels"}
    hist = np.bincount(hue[candidates].astype(np.int32), minlength=180).astype(np.float64)
    # Ignore broad low saturation residues; circular smoothing makes hue 179 adjacent to 0.
    hist = (np.roll(hist, 2) + 2*np.roll(hist, 1) + 3*hist + 2*np.roll(hist, -1) + np.roll(hist, -2)) / 9.0
    mode = int(np.argmax(hist))
    peak = float(hist[mode])
    total = float(hist.sum())
    dominance = peak / max(1.0, total)
    if dominance < 0.025:
        return None, {"available": False, "reason": "no_dominant_ink_hue", "hue_dominance": round(dominance, 4)}
    hue_distance = np.minimum((hue.astype(np.int16) - mode) % 180, (mode - hue.astype(np.int16)) % 180)
    mask = (hue_distance <= 13) & (sat >= 24) & (val <= 246)
    # Suppress extremely tiny components, but preserve dots and punctuation.
    binary = mask.astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    cleaned = np.zeros_like(binary)
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= 2:
            cleaned[labels == i] = 255
    if int(np.count_nonzero(cleaned)) < 120:
        return None, {"available": False, "reason": "chroma_mask_too_small", "dominant_hue": mode}
    return cleaned, {"available": True, "dominant_hue": mode, "hue_dominance": round(dominance, 4),
                     "ink_pixels": int(np.count_nonzero(cleaned))}


def _build_views(image: Image.Image) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import cv2
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    h, w = gray.shape
    views: dict[str, np.ndarray] = {}
    for name, block, c in (("adaptive_31", 31, 7), ("adaptive_51", 51, 9), ("adaptive_71", 71, 9)):
        b = max(21, min(81, block if min(h, w) >= 180 else 21))
        if b % 2 == 0:
            b += 1
        views[name] = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY_INV, b, c)
    views["otsu"] = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    chroma, chroma_diag = _dominant_chroma_mask(rgb)
    if chroma is not None:
        views["chromatic_ink"] = chroma
    # Remove only isolated single-pixel noise in grayscale views; do not erase
    # small detached Hebrew marks such as dots, which can be meaningful.
    for key, mask in list(views.items()):
        if key == "chromatic_ink":
            continue
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        cleaned = np.zeros_like(mask)
        for idx in range(1, count):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area >= 2:
                cleaned[labels == idx] = 255
        views[key] = cleaned
    return views, {"view_names": list(views), "chroma": chroma_diag}


def _cluster_detections(detections: list[dict[str, Any]], tolerance: float) -> list[dict[str, Any]]:
    ordered = sorted(detections, key=lambda x: x["y"])
    clusters: list[list[dict[str, Any]]] = []
    for item in ordered:
        if not clusters or item["y"] - float(np.mean([x["y"] for x in clusters[-1]])) > tolerance:
            clusters.append([item])
        else:
            clusters[-1].append(item)
    merged = []
    for cluster in clusters:
        per_view: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in cluster:
            per_view[item["view"]].append(item)
        # One vote per view. Keep the strongest detection for each view.
        chosen = [max(items, key=lambda x: x["strength"]) for items in per_view.values()]
        weights = np.asarray([max(0.05, x["strength"]) for x in chosen], dtype=np.float64)
        ys = np.asarray([x["y"] for x in chosen], dtype=np.float64)
        merged.append({"y": float(np.average(ys, weights=weights)),
                       "support": len(chosen), "views": sorted(per_view),
                       "dispersion": float(np.std(ys)) if len(ys) > 1 else 0.0,
                       "strength": float(np.mean(weights))})
    return merged


def _line_polygon(mask: np.ndarray, y0: int, y1: int, x0: int, x1: int,
                  bins: int = 14, pad: int = 3) -> list[list[float]]:
    """Approximate a curved/slanted line envelope with a smoothed polygon."""
    h, w = mask.shape
    width = max(1, x1 - x0)
    edges = np.linspace(x0, x1, bins + 1).astype(int)
    tops, bottoms, centers = [], [], []
    for i in range(bins):
        xa, xb = int(edges[i]), int(max(edges[i] + 1, edges[i + 1]))
        region = mask[max(0, y0):min(h, y1), max(0, xa):min(w, xb)] > 0
        yy = np.flatnonzero(region.any(axis=1))
        if len(yy) >= 1:
            ys = np.where(region)[0] + max(0, y0)
            tops.append(float(np.percentile(ys, 5)) - pad)
            bottoms.append(float(np.percentile(ys, 95)) + pad)
            centers.append((xa + xb) / 2.0)
        else:
            tops.append(np.nan); bottoms.append(np.nan); centers.append((xa + xb) / 2.0)
    valid = np.isfinite(tops) & np.isfinite(bottoms)
    if valid.sum() < max(2, int(math.ceil(bins * 0.60))):
        return [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]
    xs = np.asarray(centers, dtype=np.float64)
    top = np.interp(xs, xs[valid], np.asarray(tops)[valid])
    bottom = np.interp(xs, xs[valid], np.asarray(bottoms)[valid])
    # Smooth local glyph excursions into a stable line envelope. A modest
    # Gaussian keeps broad curvature but suppresses spikes from isolated tall
    # letters, punctuation and detached dots.
    import cv2
    if bins >= 3:
        top = cv2.GaussianBlur(top.astype(np.float32).reshape(-1, 1), (1, 0), 1.15).ravel()
        bottom = cv2.GaussianBlur(bottom.astype(np.float32).reshape(-1, 1), (1, 0), 1.15).ravel()
        # Avoid abrupt bin-to-bin jumps that create self-crossing-looking edges.
        for arr in (top, bottom):
            for k in range(1, len(arr)):
                arr[k] = np.clip(arr[k], arr[k-1] - max(3.0, (y1-y0)*0.18),
                                 arr[k-1] + max(3.0, (y1-y0)*0.18))
    top = np.clip(top, 0, h - 1)
    bottom = np.clip(bottom, 1, h)
    poly = [[float(x), float(y)] for x, y in zip(xs, top)]
    poly.extend([[float(x), float(y)] for x, y in zip(xs[::-1], bottom[::-1])])
    return poly


def _tight_x(mask: np.ndarray, y0: int, y1: int, glyph_h: int) -> tuple[int, int] | None:
    row = mask[y0:y1] > 0
    if not row.size:
        return None
    profile = row.sum(axis=0)
    active = np.flatnonzero(profile >= max(1, int((y1-y0) * 0.025)))
    if active.size == 0:
        active = np.flatnonzero(profile > 0)
    if active.size == 0:
        return None
    pad = max(7, int(round(glyph_h * 0.9)))
    x0 = max(0, int(active[0]) - pad)
    x1 = min(mask.shape[1], int(active[-1]) + 1 + pad)
    return (x0, x1) if x1 - x0 >= max(18, glyph_h * 1.4) else None


def segment_page_hybrid(image: Image.Image, max_lines: int = 180) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate a multi-view consensus segmentation and per-line review signals."""
    import cv2
    source = ImageOps.exif_transpose(image.copy()).convert("RGB")
    rgb = np.asarray(source)
    h, w = rgb.shape[:2]
    if min(h, w) < 100:
        return [], {"status": "needs_review", "reason": "page_too_small"}
    views, view_diag = _build_views(source)
    detections: list[dict[str, Any]] = []
    view_profiles: dict[str, np.ndarray] = {}
    view_pitches: dict[str, int | None] = {}
    view_glyphs: dict[str, int] = {}
    view_peak_counts: dict[str, int] = {}
    view_peak_locations: dict[str, list[int]] = {}
    from handwriting_page import _estimate_glyph_height
    for name, mask in views.items():
        glyph = _estimate_glyph_height(mask)
        proj = np.count_nonzero(mask, axis=1).astype(np.float32)
        pitch, pitch_conf = _estimate_pitch(proj, glyph)
        peaks, peak_diag = _find_peaks(proj, pitch, glyph)
        smoothed = _smooth(proj, max(1.7, min(3.8, glyph * 0.25)))
        scale = max(float(np.percentile(smoothed, 95)), 1.0)
        norm = smoothed / scale
        view_profiles[name] = norm
        view_pitches[name] = pitch
        view_glyphs[name] = glyph
        view_peak_counts[name] = len(peaks)
        view_peak_locations[name] = [int(x) for x in peaks]
        for peak in peaks:
            lo, hi = max(0, peak - max(4, glyph)), min(h, peak + max(5, glyph + 1))
            local_strength = float(smoothed[peak] / scale)
            baseline = float(np.median(smoothed[lo:hi])) if hi > lo else 0.0
            detections.append({"y": int(peak), "view": name,
                               "strength": max(0.05, local_strength - baseline / scale),
                               "pitch": pitch, "pitch_confidence": pitch_conf})
    if not detections:
        return [], {"status": "needs_review", "reason": "no_line_peaks", **view_diag}

    pitch_values = [x for x in view_pitches.values() if x]
    pitch = int(round(float(np.median(pitch_values)))) if pitch_values else max(18, int(h * 0.035))
    glyph_values = [x for x in view_glyphs.values() if x]
    glyph_h = max(7, int(round(float(np.median(glyph_values))))) if glyph_values else max(8, int(h * 0.018))
    tolerance = max(3.0, min(8.0, pitch * 0.22))
    clusters = _cluster_detections(detections, tolerance)
    n_views = len(views)
    centers = []
    for cluster in clusters:
        # Require support from more than one independently prepared view when possible.
        if cluster["support"] >= min(2, n_views):
            centers.append(cluster)
        elif cluster["strength"] >= 0.48:
            centers.append(cluster)
    centers.sort(key=lambda x: x["y"])
    # Merge duplicate centres only when they are too close to represent separate lines.
    deduped = []
    for item in centers:
        if deduped and item["y"] - deduped[-1]["y"] < max(10, pitch * 0.54):
            prev = deduped[-1]
            # Keep the better-supported candidate, preserving strongest local peak.
            if (item["support"], item["strength"]) > (prev["support"], prev["strength"]):
                deduped[-1] = item
        else:
            deduped.append(item)
    centers = deduped
    if not centers:
        return [], {"status": "needs_review", "reason": "no_consensus_lines", **view_diag}

    # Fused projection supplies valley boundaries between consensus centres.
    fused = np.mean(np.stack(list(view_profiles.values()), axis=0), axis=0)
    bounds = [0]
    for a, b in zip(centers, centers[1:]):
        ya, yb = int(round(a["y"])), int(round(b["y"]))
        if yb <= ya + 1:
            split = (ya + yb) // 2
        else:
            zone = fused[ya:yb + 1]
            split = ya + int(np.argmin(zone))
            # A deep local valley may lie at one extreme when two peaks merge;
            # constrain it so neither crop becomes implausibly thin.
            split = max(ya + max(3, int(pitch * 0.28)), min(yb - max(3, int(pitch * 0.28)), split))
        bounds.append(split)
    bounds.append(h)

    # Choose the ink mask with the best balance of darkness/chroma and low background noise.
    # Chroma wins only if it is sufficiently populated; otherwise adaptive_51 is used.
    if "chromatic_ink" in views:
        active_mask = views["chromatic_ink"]
        mask_choice = "chromatic_ink"
    else:
        active_mask = views.get("adaptive_51", next(iter(views.values())))
        mask_choice = "adaptive_51"
    entries = []
    line_diags = []
    for idx, center in enumerate(centers):
        y0, y1 = int(bounds[idx]), int(bounds[idx + 1])
        if y1 <= y0 + 3:
            continue
        # Valley boundaries are the primary separator. Do not expand crops to
        # a fixed pitch around the centre: that caused adjacent lines to overlap.
        crop_y0, crop_y1 = y0, y1
        tight = _tight_x(active_mask, crop_y0, crop_y1, glyph_h)
        if tight is None:
            # Fall back to the fused foreground across views.
            union = np.maximum.reduce(list(views.values()))
            tight = _tight_x(union, crop_y0, crop_y1, glyph_h)
        if tight is None:
            continue
        x0, x1 = tight
        # Internal boundaries remain shared and non-overlapping. Add no vertical
        # padding here; the local polygon itself has a small safety margin.
        crop = source.crop((x0, crop_y0, x1, crop_y1))
        polygon = _line_polygon(active_mask, crop_y0, crop_y1, x0, x1,
                                bins=max(10, min(20, int((x1-x0)/28))), pad=max(2, glyph_h // 4))
        region = active_mask[crop_y0:crop_y1, x0:x1] > 0
        ink_pixels = int(region.sum())
        width_ratio = (x1-x0) / w
        support_ratio = center["support"] / max(1, n_views)
        dispersion_score = max(0.0, 1.0 - center["dispersion"] / max(1.0, tolerance))
        span_score = min(1.0, width_ratio / 0.55)
        ink_score = min(1.0, ink_pixels / max(20.0, (x1-x0) * glyph_h * 0.025))
        line_score = 100.0 * (0.48*support_ratio + 0.24*dispersion_score + 0.16*span_score + 0.12*ink_score)
        review_reasons = []
        if support_ratio < 0.50:
            review_reasons.append("מעט_מסכות_תומכות")
        if center["dispersion"] > tolerance * 0.7:
            review_reasons.append("אי_הסכמה_במיקום_השורה")
        if width_ratio < 0.18:
            review_reasons.append("שורה_קצרה_או_מקטע_בודד")
        if crop_y1 - crop_y0 > pitch * 1.75:
            review_reasons.append("אזור_גבוה_מהרגיל")
        entries.append({
            "id": f"hybrid_{idx+1:04d}", "crop": crop,
            "bbox": [int(x0), int(crop_y0), int(x1), int(crop_y1)],
            "polygon": polygon,
            "column": "full", "center_y": round(float(center["y"]), 3),
            "confidence_score": round(float(line_score), 2),
            "confidence_kind": "structural_consistency_not_accuracy_probability",
            "review_required": bool(review_reasons), "review_reasons": review_reasons,
            "supporting_views": center["views"], "support_count": center["support"],
            "center_dispersion_px": round(float(center["dispersion"]), 3),
            "ink_pixels": ink_pixels,
        })
        line_diags.append({"line": idx+1, "center_y": round(float(center["y"]), 2),
                           "support_count": center["support"], "supporting_views": center["views"],
                           "confidence_score": round(float(line_score), 2),
                           "review_required": bool(review_reasons), "review_reasons": review_reasons,
                           "bbox": [int(x0), int(crop_y0), int(x1), int(crop_y1)]})
        if len(entries) >= max_lines:
            break

    # Refine coarse horizontal bands into locally curved envelopes. This is a
    # geometry-only postprocessor: it does not read or invent OCR text.
    from .geometry_refine import refine_line_geometry
    entries, geometry_diag = refine_line_geometry(source, active_mask, entries, pitch, glyph_h)
    line_diags = [
        {"line": idx + 1, "center_y": entry.get("center_y"),
         "bbox": entry.get("bbox"), "confidence_score": entry.get("confidence_score"),
         "review_required": entry.get("review_required", False),
         "review_reasons": entry.get("review_reasons", []),
         "geometry_refinement": entry.get("geometry_refinement", {})}
        for idx, entry in enumerate(entries)
    ]

    gaps = np.diff([x["y"] for x in centers])
    gap_cv = float(np.std(gaps) / max(1.0, np.mean(gaps))) if len(gaps) > 1 else 0.0
    page_support = float(np.mean([x["support"] / max(1, n_views) for x in centers]))
    page_dispersion = float(np.mean([x["dispersion"] for x in centers])) if centers else 0.0
    gap_diagnostics = []
    for gap_index, gap_value in enumerate(gaps):
        ratio = float(gap_value) / max(1.0, pitch)
        if ratio < 0.62:
            kind = "small_gap_possible_split_or_tightly_spaced_lines"
        elif ratio > 1.75:
            kind = "large_gap_possible_missing_line_or_paragraph_break"
        else:
            continue
        gap_item = {"between_lines": [gap_index+1, gap_index+2],
                    "gap_px": round(float(gap_value), 3),
                    "ratio_to_estimated_pitch": round(ratio, 4), "kind": kind}
        gap_diagnostics.append(gap_item)
        for target_index in (gap_index, gap_index+1):
            if target_index < len(entries):
                entries[target_index]["review_required"] = True
                entries[target_index]["review_reasons"] = list(dict.fromkeys(
                    list(entries[target_index].get("review_reasons", [])) + [kind]))
    line_diags = [
        {"line": idx + 1, "center_y": entry.get("center_y"),
         "bbox": entry.get("bbox"), "confidence_score": entry.get("confidence_score"),
         "review_required": entry.get("review_required", False),
         "review_reasons": entry.get("review_reasons", []),
         "geometry_refinement": entry.get("geometry_refinement", {})}
        for idx, entry in enumerate(entries)
    ]
    anomalous_gaps = [float(x["gap_px"]) for x in gap_diagnostics]
    page_score = 100.0 * (0.58 * page_support + 0.25 * max(0.0, 1.0-gap_cv) +
                          0.17 * max(0.0, 1.0-page_dispersion/max(1.0, tolerance)))
    status = "good_internal_agreement" if page_score >= 80 and not anomalous_gaps else "needs_review"
    diag = {
        "engine_id": "kitav_hybrid_multiview_curved_v2", "method": "multiview_threshold_chroma_consensus_with_curved_local_polygons",
        "status": status, "line_count": len(entries), "candidate_centers": len(centers),
        "estimated_pitch_px": pitch, "estimated_glyph_height_px": glyph_h,
        "views": view_diag, "mask_used_for_crops": mask_choice,
        "view_pitches": view_pitches, "view_glyph_heights": view_glyphs,
        "view_peak_counts": view_peak_counts, "view_peak_locations": view_peak_locations,
        "page_structural_score": round(float(page_score), 2),
        "score_kind": "structural_consistency_not_accuracy_probability",
        "mean_support_ratio": round(page_support, 4), "mean_center_dispersion_px": round(page_dispersion, 3),
        "gap_coefficient_of_variation": round(gap_cv, 4),
        "anomalous_line_gaps_px": [round(x, 2) for x in anomalous_gaps],
        "line_spacing_anomalies": gap_diagnostics,
        "review_line_count": sum(1 for x in entries if x["review_required"]),
        "geometry_refinement": geometry_diag,
        "lines": line_diags,
        "limitations": [
            "אין סימון אמת אנושי למכתב; הציון מתאר הסכמה מבנית בין מסכות בלבד.",
            "מסמך עם שורות עקומות מאוד או כתיבה אנכית עשוי לדרוש מנוע ייעודי.",
            "קו הייחוס topline/baseline אינו נאמד בגרסה זו; נשמרת גיאומטריית האזור בלבד."
        ],
    }
    return entries, diag
