# -*- coding: utf-8 -*-
"""Geometry refinement for difficult handwritten line layouts.

The module refines a coarse horizontal line segmentation into locally curved
line envelopes. It also detects connected ink components that cross an
inter-line separator. Scores are diagnostic signals, not accuracy estimates.
"""
from __future__ import annotations

from typing import Any
import math

import numpy as np
from PIL import Image, ImageDraw


def _smooth_1d(values: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    try:
        import cv2
        return cv2.GaussianBlur(values, (1, 0), max(0.5, sigma)).ravel()
    except Exception:
        radius = max(1, int(round(sigma * 2)))
        x = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-(x*x) / max(1e-6, 2*sigma*sigma))
        kernel /= kernel.sum()
        return np.convolve(values.ravel(), kernel, mode="same").astype(np.float32)


def _limit_step(values: np.ndarray, max_step: float) -> np.ndarray:
    out = np.asarray(values, dtype=np.float32).copy()
    for i in range(1, len(out)):
        out[i] = np.clip(out[i], out[i-1] - max_step, out[i-1] + max_step)
    for i in range(len(out)-2, -1, -1):
        out[i] = np.clip(out[i], out[i+1] - max_step, out[i+1] + max_step)
    return out


def _estimate_local_path(mask: np.ndarray, center_y: float, pitch: float,
                         glyph_h: int, edges: np.ndarray) -> tuple[np.ndarray, float, list[bool]]:
    """Estimate a smooth local vertical centre path from per-column-bin ink profiles."""
    height, width = mask.shape
    half_window = max(glyph_h * 1.05, pitch * 0.43)
    y0 = max(0, int(math.floor(center_y - half_window)))
    y1 = min(height, int(math.ceil(center_y + half_window + 1)))
    values: list[float] = []
    valid: list[bool] = []
    for left, right in zip(edges[:-1], edges[1:]):
        left = max(0, min(width-1, int(left)))
        right = max(left+1, min(width, int(right)))
        roi = mask[y0:y1, left:right]
        if roi.size == 0:
            values.append(float(center_y)); valid.append(False); continue
        profile = roi.sum(axis=1).astype(np.float32)
        profile = _smooth_1d(profile, max(0.7, glyph_h * 0.075))
        if not len(profile) or float(profile.max(initial=0)) < max(1.0, (right-left) * 0.018):
            values.append(float(center_y)); valid.append(False); continue
        peak = int(np.argmax(profile))
        radius = max(2, int(round(glyph_h * 0.42)))
        a, b = max(0, peak-radius), min(len(profile), peak+radius+1)
        weights = profile[a:b]
        denom = float(weights.sum())
        local = float((np.arange(a, b) * weights).sum() / denom) if denom > 1e-6 else float(peak)
        values.append(float(y0 + local)); valid.append(True)

    arr = np.asarray(values, dtype=np.float32)
    valid_arr = np.asarray(valid, dtype=bool)
    coverage = float(valid_arr.mean()) if len(valid_arr) else 0.0
    if valid_arr.any():
        idx = np.arange(len(arr))
        arr[~valid_arr] = np.interp(idx[~valid_arr], idx[valid_arr], arr[valid_arr])
    else:
        arr[:] = float(center_y)
    arr = _smooth_1d(arr, 1.25)
    arr = _limit_step(arr, max(2.0, glyph_h * 0.48))
    # Keep the local path within the search corridor; it must not jump to a neighbour.
    arr = np.clip(arr, center_y-half_window, center_y+half_window)
    return arr.astype(np.float32), coverage, valid


def _component_crossings(mask: np.ndarray, paths: list[np.ndarray], edges: np.ndarray,
                         pitch: float, glyph_h: int) -> tuple[list[dict[str, Any]], list[set[int]]]:
    """Find connected components with ink on both sides of a local inter-line boundary."""
    try:
        import cv2
    except Exception:
        return [], [set() for _ in paths]
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    crossings: list[dict[str, Any]] = []
    affected: list[set[int]] = [set() for _ in paths]
    min_h = max(int(glyph_h * 1.05), int(pitch * 0.62))
    for label in range(1, count):
        x, y, cw, ch, area = [int(v) for v in stats[label]]
        if ch < min_h or area < 5:
            continue
        ys, xs = np.where(labels[y:y+ch, x:x+cw] == label)
        if len(xs) < 5:
            continue
        xs = xs + x; ys = ys + y
        for line_idx in range(len(paths)-1):
            # Boundary is halfway between neighbouring local centre paths.
            centres = (paths[line_idx] + paths[line_idx+1]) / 2.0
            bin_centres = (edges[:-1] + edges[1:]) / 2.0
            boundary_at_pixels = np.interp(xs, bin_centres, centres,
                                           left=float(centres[0]), right=float(centres[-1]))
            signed = ys.astype(np.float32) - boundary_at_pixels
            if float(signed.min(initial=0)) < -1.5 and float(signed.max(initial=0)) > 1.5:
                # A connected ink component crosses the separator. This is a review cue,
                # not proof of an erroneous merge: tall letters can legitimately intrude.
                crossings.append({"component_id": label, "bbox": [x, y, x+cw, y+ch],
                                  "area": area, "between_lines": [line_idx+1, line_idx+2]})
                affected[line_idx].add(label)
                affected[line_idx+1].add(label)
    return crossings, affected


def refine_line_geometry(image: Image.Image, mask: np.ndarray,
                         entries: list[dict[str, Any]], pitch: int,
                         glyph_h: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Create curved, non-overlapping line envelopes and mask neighbour ink.

    Inputs are coarse line entries with `center_y`. The returned entries keep the
    same IDs/order while receiving a curved polygon, tighter bbox and masked crop.
    """
    if not entries:
        return entries, {"enabled": True, "status": "skipped_no_lines"}
    source = image.convert("RGB")
    binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
    height, width = binary.shape
    pitch = max(12, int(pitch))
    glyph_h = max(5, int(glyph_h))
    # Bin widths around 16–24 px on the 500 px letter, and cap cost on large pages.
    bin_count = max(16, min(96, int(round(width / 19.0))))
    edges = np.linspace(0, width, bin_count+1).astype(int)
    edges[-1] = width
    edges = np.maximum.accumulate(edges)

    centres = [float(item.get("center_y", (item["bbox"][1]+item["bbox"][3])/2)) for item in entries]
    paths: list[np.ndarray] = []
    path_coverages: list[float] = []
    path_validity: list[list[bool]] = []
    for cy in centres:
        path, coverage, valid = _estimate_local_path(binary, cy, pitch, glyph_h, edges)
        paths.append(path); path_coverages.append(coverage); path_validity.append(valid)

    crossings, affected_components = _component_crossings(binary, paths, edges, pitch, glyph_h)
    updated: list[dict[str, Any]] = []
    line_reports: list[dict[str, Any]] = []
    for idx, old in enumerate(entries):
        current = paths[idx]
        prev = paths[idx-1] if idx > 0 else None
        nxt = paths[idx+1] if idx+1 < len(paths) else None
        top_values: list[float] = []
        bottom_values: list[float] = []
        active_bins: list[int] = []
        ink_counts: list[int] = []
        for bi, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
            left, right = int(left), int(right)
            if right <= left:
                continue
            cy = float(current[bi])
            upper = ((float(prev[bi])+cy)/2.0 if prev is not None else cy-pitch*0.52)
            lower = ((cy+float(nxt[bi]))/2.0 if nxt is not None else cy+pitch*0.52)
            # Guard against crossing or implausibly narrow local corridors.
            upper = max(0.0, min(upper, cy- max(2.0, glyph_h*0.25)))
            lower = min(float(height), max(lower, cy+max(2.0, glyph_h*0.25)))
            ya = max(0, int(math.floor(upper)))
            yb = min(height, int(math.ceil(lower)))
            roi = binary[ya:yb, left:right]
            ys = np.where(roi > 0)[0]
            count = int(len(ys))
            ink_counts.append(count)
            if count:
                abs_ys = ys + ya
                # Preserve every foreground pixel in this row corridor; smoothing
                # and the safety pad happen below. Percentiles clipped detached marks.
                y_top = float(np.min(abs_ys))
                y_bottom = float(np.max(abs_ys))
                y_top = max(upper, y_top)
                y_bottom = min(lower, y_bottom)
                active_bins.append(bi)
            else:
                y_top = max(upper, cy-glyph_h*0.48)
                y_bottom = min(lower, cy+glyph_h*0.48)
            top_values.append(y_top); bottom_values.append(y_bottom)

        if len(active_bins) < max(3, int(bin_count*0.12)):
            # Keep the original geometry if local evidence is too sparse.
            item = dict(old)
            item["geometry_refinement"] = {"status": "fallback_sparse_local_evidence",
                                            "path_coverage": round(path_coverages[idx], 4)}
            updated.append(item)
            line_reports.append({"line": idx+1, **item["geometry_refinement"]})
            continue

        first, last = min(active_bins), max(active_bins)
        # Smooth envelope coordinates but retain broad curves and local slopes.
        top = _smooth_1d(np.asarray(top_values, dtype=np.float32), 0.9) - max(3.5, glyph_h*0.38)
        bottom = _smooth_1d(np.asarray(bottom_values, dtype=np.float32), 0.9) + max(3.5, glyph_h*0.38)
        # Keep boundaries non-crossing and within this row's local corridor.
        top = np.clip(top, 0, height-1)
        bottom = np.clip(bottom, 1, height)
        for bi in range(len(top)):
            cy = float(current[bi])
            upper = ((float(prev[bi])+cy)/2.0 if prev is not None else cy-pitch*0.52)
            lower = ((cy+float(nxt[bi]))/2.0 if nxt is not None else cy+pitch*0.52)
            # A 0.75 px inset keeps neighbouring polygon rasters disjoint at
            # their shared local separator, including inclusive raster edge rules.
            top[bi] = max(float(upper)+1.5, min(float(top[bi]), cy-glyph_h*0.12))
            bottom[bi] = min(float(lower)-1.5, max(float(bottom[bi]), cy+glyph_h*0.12))
            if bottom[bi] <= top[bi]+1:
                top[bi] = max(0, cy-glyph_h*0.45)
                bottom[bi] = min(height, cy+glyph_h*0.45)

        # Values were measured inside each bin, so place them at bin centres
        # (not at the left edge for the upper contour and right edge for the
        # lower contour). Extend half a bin at both ends. This avoids a systematic
        # horizontal shift that used to cut ink on slanted/curved lines.
        x_centres = (edges[:-1].astype(np.float32) + edges[1:].astype(np.float32)) / 2.0
        poly: list[list[float]] = [[float(edges[first]), float(top[first])]]
        for bi in range(first, last+1):
            poly.append([float(x_centres[bi]), float(top[bi])])
        poly.append([float(edges[last+1]), float(top[last])])
        poly.append([float(edges[last+1]), float(bottom[last])])
        for bi in range(last, first-1, -1):
            poly.append([float(x_centres[bi]), float(bottom[bi])])
        poly.append([float(edges[first]), float(bottom[first])])
        # Polygon bounding box with a small safety margin.
        arr = np.asarray(poly, dtype=np.float32)
        x0 = max(0, int(math.floor(float(arr[:,0].min())))-1)
        y0 = max(0, int(math.floor(float(arr[:,1].min())))-1)
        x1 = min(width, int(math.ceil(float(arr[:,0].max())))+1)
        y1 = min(height, int(math.ceil(float(arr[:,1].max())))+1)
        if x1 <= x0 or y1 <= y0:
            item = dict(old)
            item["geometry_refinement"] = {"status": "fallback_invalid_geometry"}
            updated.append(item); line_reports.append({"line": idx+1, **item["geometry_refinement"]})
            continue

        # Mask outside the line polygon to the local paper colour, preventing neighbour
        # fragments from leaking into line-level OCR crops.
        crop = source.crop((x0, y0, x1, y1))
        local_poly = [(int(round(x-x0)), int(round(y-y0))) for x, y in poly]
        polygon_mask = Image.new("L", crop.size, 0)
        ImageDraw.Draw(polygon_mask).polygon(local_poly, fill=255)
        rgb_crop = np.asarray(crop).copy()
        border = np.concatenate((rgb_crop[0,:,:], rgb_crop[-1,:,:], rgb_crop[:,0,:], rgb_crop[:,-1,:]), axis=0)
        bg = tuple(int(v) for v in np.median(border, axis=0)) if len(border) else (255,255,255)
        crop = Image.composite(crop, Image.new("RGB", crop.size, bg), polygon_mask)
        polygon_mask_array = np.asarray(polygon_mask) > 0
        original_mask_crop = binary[y0:y1, x0:x1] > 0
        retained_ink = int(np.count_nonzero(original_mask_crop & polygon_mask_array))
        corridor_ink = int(sum(ink_counts))
        ink_retention = retained_ink / max(1, corridor_ink)

        path_segment = current[first:last+1]
        path_y_range = float(path_segment.max()-path_segment.min()) if len(path_segment) else 0.0
        path_std = float(np.std(path_segment)) if len(path_segment) else 0.0
        if len(path_segment) >= 2:
            x_centres = (edges[first:last+1] + edges[first+1:last+2]) / 2.0
            slope = float(np.polyfit(x_centres.astype(np.float64), path_segment.astype(np.float64), 1)[0])
        else:
            slope = 0.0
        review_reasons = list(old.get("review_reasons", []))
        geometry_notes = []
        curve_flag_threshold = max(glyph_h*0.65, pitch*0.18)
        if path_coverages[idx] < 0.28:
            review_reasons.append("ראיות_מקומיות_דלילות")
        if path_y_range > curve_flag_threshold:
            geometry_notes.append("שורה_עקומה_או_נטויה_והותאמה_גאומטרית")
        if ink_retention < 0.90:
            review_reasons.append("ייתכן_שדיו_נחתך_בגבול_המצולע")
        if affected_components[idx]:
            review_reasons.append("רכיב_דיו_חוצה_גבול_בין_שורות")
        review_reasons = list(dict.fromkeys(review_reasons))
        updated_item = dict(old)
        updated_item.update({
            "crop": crop,
            "bbox": [x0, y0, x1, y1],
            "polygon": poly,
            "line_center_path": [[float((edges[bi]+edges[bi+1])/2.0), float(current[bi])] for bi in range(first,last+1)],
            "geometry_refinement": {
                "status": "refined", "path_coverage": round(path_coverages[idx], 4),
                "curve_vertical_range_px": round(path_y_range, 3),
                "curve_std_px": round(path_std, 3),
                "slope_px_per_100px": round(slope*100.0, 3),
                "active_bins": len(active_bins), "bins_total": bin_count,
                "ink_pixels_in_corridor": corridor_ink,
                "ink_pixels_retained_inside_polygon": retained_ink,
                "ink_retention_ratio": round(ink_retention, 5),
                "potential_cross_line_components": sorted(affected_components[idx]),
            },
            "review_required": bool(review_reasons),
            "review_reasons": review_reasons,
            "geometry_notes": geometry_notes,
        })
        updated.append(updated_item)
        line_reports.append({"line": idx+1, "status": "refined",
                             **updated_item["geometry_refinement"],
                             "bbox": updated_item["bbox"],
                             "review_required": updated_item["review_required"],
                             "review_reasons": review_reasons,
                             "geometry_notes": geometry_notes})

    # Determine whether neighbouring local paths approach/cross one another.
    tight_pairs = []
    for idx in range(len(paths)-1):
        gap = paths[idx+1] - paths[idx]
        min_gap = float(gap.min(initial=np.inf))
        if min_gap < max(5.0, glyph_h*0.75):
            tight_pairs.append({"lines": [idx+1, idx+2], "minimum_center_gap_px": round(min_gap, 3)})
    diag = {
        "enabled": True,
        "status": "refined_with_review_flags" if crossings or tight_pairs else "refined",
        "method": "local_projection_curve_paths_midline_partition_polygon_mask",
        "bin_count": bin_count,
        "path_coverage_mean": round(float(np.mean(path_coverages)), 4),
        "curve_line_count": sum(1 for item in line_reports if item.get("curve_vertical_range_px", 0) > max(glyph_h*0.65, pitch*0.18)),
        "potential_cross_line_component_count": len(crossings),
        "potential_cross_line_components": crossings[:100],
        "tight_neighbour_pairs": tight_pairs,
        "lines": line_reports,
        "limitations": [
            "זיהוי רכיב דיו שחוצה גבול הוא סימן לבדיקה, לא הוכחה לאיחוד שורות.",
            "קו המרכז המקומי הוא אומדן גאומטרי ואינו baseline או topline מאומת.",
            "ללא סימון אמת אנושי אין בכך מדידת דיוק.",
        ],
    }
    return updated, diag
