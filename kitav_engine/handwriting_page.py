# -*- coding: utf-8 -*-
"""חלוקה ניסיונית של עמוד כתב יד לשורות, והעברת כל שורה ל-HeOCR.

המודול אינו מבצע השלמה לשונית. כל שורה מזוהה בנפרד, עם מיקום המקור שלה.
"""
from __future__ import annotations

from io import BytesIO
from typing import Any


def _runs(mask, max_gap=0):
    import numpy as np
    pos = np.flatnonzero(np.asarray(mask, dtype=bool))
    if pos.size == 0:
        return []
    cuts = np.where(np.diff(pos) > max_gap + 1)[0] + 1
    chunks = np.split(pos, cuts)
    return [(int(c[0]), int(c[-1]) + 1) for c in chunks if c.size]


def _estimate_glyph_height(binary):
    import cv2
    import numpy as np
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    heights = []
    page_h, page_w = binary.shape[:2]
    for x, y, w, h, area in stats[1:]:
        if area < 7 or h < 4:
            continue
        if h > page_h * 0.12 or w > page_w * 0.22:
            continue
        if w > h * 8:
            continue
        heights.append(h)
    if not heights:
        return max(12, int(page_h * 0.018))
    return max(8, int(np.median(heights)))


def _smooth_1d(values, sigma):
    """Gaussian smoothing for a 1-D projection without a SciPy dependency."""
    import numpy as np
    sigma = max(0.6, float(sigma))
    radius = max(2, int(round(sigma * 3)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    kernel /= max(float(kernel.sum()), 1e-8)
    return np.convolve(np.asarray(values, dtype=np.float32), kernel, mode="same")


def _estimate_line_pitch(projection, glyph_h):
    """Estimate the recurring vertical distance between handwritten lines.

    Connected-component height is a poor proxy for cursive Hebrew: many letters
    break into small strokes. A normalized autocorrelation of the row projection
    is more stable when several lines share a similar writing rhythm.
    """
    import numpy as np
    values = np.asarray(projection, dtype=np.float32)
    if values.size < 100 or float(values.max(initial=0)) <= 0:
        return None, 0.0
    smooth = _smooth_1d(values, max(2.0, min(6.0, glyph_h * 0.28)))
    centered = smooth - float(np.mean(smooth))
    low_lag = max(10, int(round(glyph_h * 1.35)))
    high_lag = min(120, int(round(glyph_h * 12.5)), values.size // 3)
    if high_lag <= low_lag + 3:
        return None, 0.0
    scores = []
    for lag in range(low_lag, high_lag + 1):
        a, b = centered[:-lag], centered[lag:]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        score = float(np.dot(a, b) / denom) if denom > 1e-8 else 0.0
        scores.append((score, lag))
    # Prefer a local maximum, so a broad, noisy plateau does not select an
    # arbitrary distance. A strong fundamental usually outranks its multiples.
    local = []
    for i, (score, lag) in enumerate(scores):
        before = scores[i - 1][0] if i else -1.0
        after = scores[i + 1][0] if i + 1 < len(scores) else -1.0
        if score >= before and score > after:
            local.append((score, lag))
    if not local:
        local = scores
    best_score, best_lag = max(local, key=lambda item: item[0])
    if best_score < 0.22:
        return None, round(best_score, 4)
    return int(best_lag), round(best_score, 4)


def _line_bands(binary, glyph_h, return_diagnostics=False):
    """Find complete line bands using estimated line pitch + projection valleys.

    Earlier versions suppressed peaks using connected-component height alone.
    In cursive handwriting that height was often too small, creating several
    crops from one written line. This version estimates the page's line pitch
    from the row-projection autocorrelation and uses it to suppress duplicate
    peaks before placing boundaries at valleys.
    """
    import numpy as np

    height, width = binary.shape[:2]
    raw_projection = np.count_nonzero(binary, axis=1).astype(np.float32)
    pitch, pitch_confidence = _estimate_line_pitch(raw_projection, glyph_h)
    sigma = max(2.0, min(6.0, (pitch or glyph_h * 2.4) * 0.12))
    projection = _smooth_1d(raw_projection, sigma)
    peak_floor = max(8.0, float(np.percentile(projection, 90)) * 0.22)
    margin = max(3, int((pitch or glyph_h * 2.0) * 0.32))
    candidates = [
        i for i in range(margin, max(margin + 1, height - margin))
        if projection[i] >= peak_floor
        and projection[i] >= projection[i - 1]
        and projection[i] > projection[i + 1]
    ]
    min_distance = max(8, int(round(pitch * 0.70))) if pitch else max(12, int(round(glyph_h * 2.2)))
    peaks: list[int] = []
    # Greedy non-maximum suppression: keep the strongest peak in each likely
    # writing band, rather than splitting a line at every local stroke cluster.
    for index in sorted(candidates, key=lambda item: float(projection[item]), reverse=True):
        if all(abs(index - kept) >= min_distance for kept in peaks):
            peaks.append(index)
    peaks.sort()

    if not peaks:
        result = []
        diag = {"estimated_line_pitch": pitch, "line_pitch_confidence": pitch_confidence,
                "peak_count": 0, "peak_min_distance": min_distance}
        return (result, diag) if return_diagnostics else result

    valleys = []
    for left, right in zip(peaks, peaks[1:]):
        if right - left <= 1:
            valleys.append((left + right) // 2)
        else:
            # Use a smoothed valley to avoid a one-pixel hole caused by a pen
            # stroke or compression noise from shifting a boundary.
            valley_zone = projection[left:right + 1]
            valley_index = int(np.argmin(valley_zone))
            valleys.append(left + valley_index)

    edge_pad = max(4, int(round((pitch or glyph_h * 2.0) * 0.48)))
    starts = [max(0, peaks[0] - edge_pad)] + valleys
    ends = valleys + [min(height, peaks[-1] + edge_pad)]
    bands = []
    for peak, y0, y1 in zip(peaks, starts, ends):
        band_height = y1 - y0
        if projection[peak] < peak_floor or band_height < max(7, int(glyph_h * 0.7)):
            continue
        # A very large gap is legitimate between a date/title and the body;
        # reject only implausibly tall regions, not gaps based on line pitch.
        if band_height > max(110, int((pitch or glyph_h * 8) * 2.2)):
            continue
        bands.append((int(y0), int(y1)))
    diag = {"estimated_line_pitch": pitch, "line_pitch_confidence": pitch_confidence,
            "peak_count": len(peaks), "peak_min_distance": min_distance}
    return (bands, diag) if return_diagnostics else bands


def _detect_text_columns(binary, glyph_h):
    """Detect a stable page gutter before splitting writing into line crops.

    Word gaps are usually short-lived across the vertical page projection;
    a true column gutter remains almost empty across many writing lines.
    Returns x-ranges in Hebrew reading order (right column first).
    """
    import numpy as np

    height, width = binary.shape[:2]
    profile = np.count_nonzero(binary, axis=0).astype(np.float32)
    window = max(9, min(71, int(glyph_h * 2.6) | 1))
    smooth = np.convolve(profile, np.ones(window, dtype=np.float32) / window, mode="same")

    lo = int(width * 0.27)
    hi = int(width * 0.73)
    if hi - lo < max(20, glyph_h * 5):
        return [(0, width)], None

    peak_left = float(np.max(smooth[:lo])) if lo else 0.0
    peak_right = float(np.max(smooth[hi:])) if hi < width else 0.0
    total_ink = float(np.sum(profile))
    if min(peak_left, peak_right) < max(2.0, height * 0.001) or total_ink <= 0:
        return [(0, width)], None

    # A gutter must be low compared with both text-bearing sides, wide enough
    # to exceed ordinary inter-word spaces, and located around the page centre.
    valley_limit = max(1.2, min(peak_left, peak_right) * 0.095)
    low = smooth[lo:hi] <= valley_limit
    candidates = _runs(low, max_gap=max(1, int(glyph_h * 0.22)))
    min_gutter = max(int(glyph_h * 2.8), int(width * 0.028))
    max_gutter = int(width * 0.19)
    best = None
    for a0, b0 in candidates:
        a, b = lo + a0, lo + b0
        gap = b - a
        if not min_gutter <= gap <= max_gutter:
            continue
        left_ink = float(np.sum(profile[:a]))
        right_ink = float(np.sum(profile[b:]))
        if min(left_ink, right_ink) < total_ink * 0.12:
            continue
        if min(a, width - b) < width * 0.17:
            continue
        depth = 1.0 - min(1.0, float(np.mean(smooth[a:b])) / max(1.0, valley_limit))
        balance = min(left_ink, right_ink) / max(left_ink, right_ink)
        score = depth * 0.7 + balance * 0.3 + min(0.15, gap / width)
        if best is None or score > best[0]:
            best = (score, a, b)

    if best is None:
        return [(0, width)], None

    _, a, b = best
    split = (a + b) // 2
    return [(split, width), (0, split)], split


def _tight_line_crop(binary_band, x0, x1, page_width, glyph_h):
    """Tighten a line crop to its ink while keeping all words in the column."""
    import numpy as np
    region = binary_band[:, x0:x1]
    profile = np.count_nonzero(region, axis=0)
    active = np.flatnonzero(profile > max(0, int(binary_band.shape[0] * 0.006)))
    if active.size == 0:
        return None
    pad = max(6, int(glyph_h * 0.55))
    left = max(x0, x0 + int(active[0]) - pad)
    right = min(x1, x0 + int(active[-1]) + 1 + pad)
    if right - left < max(18, int(glyph_h * 1.8)):
        return None
    return left, right

def _crop_to_paper(original):
    """Conservatively crop a photographed sheet when a clear contrasting border exists."""
    import cv2
    import numpy as np

    rgb = np.asarray(original.convert("RGB"))
    h, w = rgb.shape[:2]
    if min(h, w) < 160:
        return original, (0, 0), False
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Paper is usually bright and low-saturation. Use a stricter saturation
    # ceiling: pale pink/purple mats can otherwise join to the paper and make
    # the entire photograph look like one giant sheet.
    mask = ((hsv[:, :, 2] > 170) & (hsv[:, :, 1] < 56)).astype(np.uint8) * 255
    # A small close joins the paper across subtle shadows without bridging an
    # entire coloured frame.
    close_size = max(3, min(11, int(min(h, w) * 0.014) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_size, close_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return original, (0, 0), False
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area < h * w * 0.28:
        return original, (0, 0), False
    x, y, cw, ch = cv2.boundingRect(contour)
    coverage = (cw * ch) / float(w * h)
    # Avoid cropping ordinary white scans, and reject suspiciously narrow regions.
    if coverage > 0.965 or cw < w * 0.42 or ch < h * 0.42:
        return original, (0, 0), False
    pad = max(2, int(min(h, w) * 0.006))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + cw + pad), min(h, y + ch + pad)
    return original.crop((x0, y0, x1, y1)), (x0, y0), True


def _estimate_skew_angle(gray):
    """Estimate a small page rotation from long near-horizontal rules/strokes."""
    import cv2
    import numpy as np

    h, w = gray.shape[:2]
    if min(h, w) < 180:
        return 0.0
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    k_w = max(35, int(w * 0.28))
    horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1))
    )
    lines = cv2.HoughLinesP(horizontal, 1, np.pi / 720,
                            threshold=max(25, int(w * 0.10)),
                            minLineLength=max(40, int(w * 0.20)),
                            maxLineGap=max(8, int(w * 0.035)))
    if lines is None:
        return 0.0
    angles = []
    weights = []
    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = map(float, line)
        dx, dy = x2 - x1, y2 - y1
        length = (dx * dx + dy * dy) ** 0.5
        if length < w * 0.18 or abs(dx) < 1:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if abs(angle) <= 12:
            angles.append(angle)
            weights.append(length)
    if len(angles) < 2:
        return 0.0
    angle = float(np.median(np.asarray(angles, dtype=np.float32)))
    # Ignore small fluctuations to avoid introducing needless interpolation blur.
    return angle if 0.35 <= abs(angle) <= 10 else 0.0


def _remove_rules(binary):
    """Remove ruled notebook lines for segmentation only, with a small angle fan."""
    import cv2
    import numpy as np

    h, w = binary.shape[:2]
    base_len = max(35, int(w * 0.30))
    removed = np.zeros_like(binary)
    # Deskew happens first. A few kernel lengths catch full and fragmented rules.
    for fraction in (0.30, 0.48, 0.66):
        length = max(25, int(w * fraction))
        candidate = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1))
        )
        removed = cv2.bitwise_or(removed, candidate)
    # Vertical dividers can merge columns; remove only long, thin marks.
    v_len = max(40, int(h * 0.24))
    vertical = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    )
    removed = cv2.bitwise_or(removed, vertical)
    # The line mask is used only to find bands; the recognizer receives original ink.
    cleaned = cv2.subtract(binary, removed)
    return cleaned, removed


def _map_box_to_source(box, inverse_matrix, offset, source_size):
    import cv2
    import numpy as np
    x0, y0, x1, y1 = box
    corners = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.float32)
    mapped = cv2.transform(corners, inverse_matrix)[0]
    ox, oy = offset
    sx, sy = source_size
    xa = max(0, min(sx, int(np.floor(mapped[:, 0].min() + ox))))
    ya = max(0, min(sy, int(np.floor(mapped[:, 1].min() + oy))))
    xb = max(0, min(sx, int(np.ceil(mapped[:, 0].max() + ox))))
    yb = max(0, min(sy, int(np.ceil(mapped[:, 1].max() + oy))))
    return [xa, ya, xb, yb]


def segment_handwritten_page(image, max_lines=160) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Segment a photographed Hebrew manuscript page into line crops.

    The original page coordinates are retained for review overlays. Crops sent to
    the line recognizer use the deskewed image. Notebook rules are removed only
    from the segmentation mask, never from the recognition crops.
    """
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    source = ImageOps.exif_transpose(image.copy()).convert("RGB")
    source_w, source_h = source.size
    paper, paper_offset, paper_cropped = _crop_to_paper(source)
    gray = np.asarray(ImageOps.grayscale(paper), dtype=np.uint8)
    h, w = gray.shape
    if min(w, h) < 100:
        return [], {"reason": "page_too_small", "width": source_w, "height": source_h}

    skew_angle = _estimate_skew_angle(gray)
    center = (w / 2.0, h / 2.0)
    rotation = cv2.getRotationMatrix2D(center, skew_angle, 1.0) if skew_angle else np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    rotated_rgb = cv2.warpAffine(np.asarray(paper), rotation, (w, h),
                                 flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(255, 255, 255))
    inverse_rotation = cv2.invertAffineTransform(rotation)
    original = Image.fromarray(rotated_rgb.astype(np.uint8), mode="RGB")
    gray = cv2.cvtColor(rotated_rgb, cv2.COLOR_RGB2GRAY)

    block = max(21, min(81, int(min(w, h) * 0.035) | 1))
    binary = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, block, 11)
    text_ink, removed_rules = _remove_rules(binary)
    glyph_h = _estimate_glyph_height(text_ink)
    # Vertical bands already include valley boundaries. Avoid extra vertical
    # padding here, which made adjacent line boxes overlap and confused review.
    padding_y = 0
    padding_x = max(8, int(glyph_h * 0.62))

    column_ranges, gutter_x = _detect_text_columns(text_ink, glyph_h)
    bands, line_diag = _line_bands(text_ink, glyph_h, return_diagnostics=True)
    entries = []
    ink_mask = text_ink > 0
    total_ink = int(np.count_nonzero(ink_mask))
    covered_mask = np.zeros_like(ink_mask, dtype=bool)

    for y0, y1 in bands:
        band = text_ink[y0:y1, :]
        active_ranges = column_ranges
        if gutter_x is not None:
            gutter_half = max(int(glyph_h * 1.35), int(w * 0.012))
            gx0, gx1 = max(0, gutter_x - gutter_half), min(w, gutter_x + gutter_half)
            gutter_ink = int(np.count_nonzero(band[:, gx0:gx1]))
            line_ink = max(1, int(np.count_nonzero(band)))
            if gutter_ink >= max(4, int(line_ink * 0.025)):
                active_ranges = [(0, w)]
        for column_index, (col_x0, col_x1) in enumerate(active_ranges):
            tight = _tight_line_crop(band, col_x0, col_x1, w, glyph_h)
            if tight is None:
                continue
            x0, x1 = tight
            xa, xb = max(col_x0, x0 - padding_x), min(col_x1, x1 + padding_x)
            ya, yb = max(0, y0 - padding_y), min(h, y1 + padding_y)
            crop = original.crop((xa, ya, xb, yb))
            if crop.width < max(20, glyph_h * 1.45) or crop.height < max(8, glyph_h * 0.42):
                continue
            covered_mask[ya:yb, xa:xb] |= ink_mask[ya:yb, xa:xb]
            original_bbox = _map_box_to_source((xa, ya, xb, yb), inverse_rotation,
                                               paper_offset, (source_w, source_h))
            if original_bbox[2] <= original_bbox[0] or original_bbox[3] <= original_bbox[1]:
                continue
            if active_ranges == [(0, w)]:
                column = "full"
            else:
                column = "right" if column_index == 0 and len(active_ranges) > 1 else ("left" if column_index == 1 else "full")
            entries.append({
                "crop": crop,
                "bbox": original_bbox,
                "column": column,
                "normalized_bbox": [round(original_bbox[0] / source_w, 5),
                                    round(original_bbox[1] / source_h, 5),
                                    round(original_bbox[2] / source_w, 5),
                                    round(original_bbox[3] / source_h, 5)],
            })
    entries.sort(key=lambda item: (item["bbox"][1], -item["bbox"][0]))
    entries = entries[:max_lines]
    ink_coverage = (float(np.count_nonzero(covered_mask)) / total_ink) if total_ink else 0.0
    removed_ratio = float(np.count_nonzero(removed_rules)) / max(1, int(np.count_nonzero(binary)))
    return entries, {
        "width": source_w, "height": source_h,
        "glyph_height_estimate": glyph_h,
        "line_count": len(entries), "columns": len(column_ranges),
        "gutter_x": gutter_x,
        "rules_removed_for_segmentation": True,
        "segmentation_method": "deskew-rule-removal-page-gutter-lines-v5-pitch-aware",
        **line_diag,
        "deskew_angle_degrees": round(float(skew_angle), 3),
        "paper_crop_applied": bool(paper_cropped),
        "ink_coverage": round(ink_coverage, 4),
        "rule_removal_ratio": round(removed_ratio, 4),
        "ink_pixels_after_rule_removal": total_ink,
        "diagnostic_warning": (
            "low_ink_coverage" if ink_coverage < 0.72 else None
        ),
    }


def _doc_text_and_record(doc):
    import json
    text = getattr(doc, "text", "") or ""
    record = None
    try:
        if hasattr(doc, "to_dict"):
            record = doc.to_dict()
        else:
            raw = doc.to_json()
            record = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        try:
            raw = doc.to_json()
            record = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            record = None
    return text, record


def recognize_handwritten_pages(path, page_images, page_limit=12, line_limit=160,
                                reader_mode="handwriting") -> dict[str, Any]:
    """Segment pages and let HeOCR read each single-line crop.

    reader_mode='handwriting' uses HeOCR's handwriting line reader. 'print'
    disables that reader and keeps the regular OCR reader as a comparative
    baseline; it is not expected to be the better choice for handwriting.

    HeOCR documents its bundled Hebrew handwriting reader for one-line images.
    This wrapper supplies the missing page-to-line segmentation step; it is
    experimental because segmentation and line-level reading vary by handwriting.
    """
    import heocr

    pages = []
    segmentation_diagnostics = []
    blocks = []
    all_text = []
    unread = []
    total_lines = 0
    for page_index, page_image in enumerate(page_images[:page_limit]):
        line_entries, diag = segment_handwritten_page(page_image, max_lines=max(1, line_limit - total_lines))
        segmentation_diagnostics.append({"page": page_index + 1, **diag})
        pages.append({"index": page_index, "width": diag.get("width", page_image.width),
                      "height": diag.get("height", page_image.height),
                      "columns": diag.get("columns", 1),
                      "gutter_x": diag.get("gutter_x"),
                      "segmentation_method": diag.get("segmentation_method"),
                      "signals": {"handwriting_local": {
                          "lines_detected": int(diag.get("line_count", 0) or 0),
                          "ink_coverage": float(diag.get("ink_coverage", 0) or 0),
                          "deskew_angle_degrees": float(diag.get("deskew_angle_degrees", 0) or 0),
                          "rule_removal_ratio": float(diag.get("rule_removal_ratio", 0) or 0),
                          "estimated_line_pitch": diag.get("estimated_line_pitch"),
                          "line_pitch_confidence": float(diag.get("line_pitch_confidence", 0) or 0),
                          "paper_crop_applied": bool(diag.get("paper_crop_applied", False)),
                      }},
                      "flags": ["experimental_handwriting_page_segmentation"]})
        page_text = []
        for line_index, entry in enumerate(line_entries):
            if total_lines >= line_limit:
                unread.append({"reason": "line_limit_reached", "page": page_index + 1})
                break
            total_lines += 1
            buffer = BytesIO()
            entry["crop"].save(buffer, format="PNG", optimize=True)
            try:
                # Input bytes are supported by heocr.extract. HeOCR automatically
                # invokes its bundled handwriting-line reader for a one-line crop
                # when its print readers do not read it well. Do not pass
                # the optional confidence helper: it expects a CRNN model object.
                use_handwriting_reader = reader_mode != "print"
                doc = heocr.extract(
                    buffer.getvalue(),
                    handwriting_lines=use_handwriting_reader,
                    handwriting_auto_line=use_handwriting_reader,
                    handwriting_auto_page=False,
                )
                recognized, line_record = _doc_text_and_record(doc)
                recognized = " ".join(str(recognized or "").split())
                line_unread = getattr(doc, "unread", None)
                if line_unread:
                    unread.append({"reason": "line_reader_warning", "page": page_index + 1,
                                   "line": line_index + 1, "detail": str(line_unread)[:180]})
            except Exception as exc:
                recognized = ""
                line_record = None
                unread.append({"reason": f"line_read_failed:{type(exc).__name__}",
                               "page": page_index + 1, "line": line_index + 1})

            page_text.append(recognized)
            x0, y0, x1, y1 = entry["bbox"]
            block = {
                "id": f"hw-p{page_index + 1}-l{line_index + 1}",
                "page": page_index,
                "kind": "text", "role": "body", "text": recognized,
                "bbox": [x0, y0, x1, y1],
                "lines": [{"text": recognized, "bbox": [x0, y0, x1, y1], "direction": "rtl"}],
                "route": "heocr-handwriting-line-reader",
                "column": entry.get("column", "full"),
                "segmentation_method": diag.get("segmentation_method"),
                "flags": ["page-segmented-line", "experimental"],
            }
            if not recognized:
                block["flags"].append("unread")
            blocks.append(block)
        all_text.extend([line for line in page_text if line])

    record_text = "\n".join(all_text)
    record = {"schema": "heocr_document.v1", "pages": pages, "blocks": blocks,
              "text": record_text, "_kitav_text": record_text}
    engine_version = "לא ידועה"
    try:
        from importlib.metadata import version
        engine_version = version("heocr")
    except Exception:
        pass
    if not total_lines:
        unread.append({"reason": "no_handwriting_lines_detected"})
    local_signals = [p.get("signals", {}).get("handwriting_local", {}) for p in pages]
    pitch_values = [float(item["estimated_line_pitch"]) for item in local_signals
                    if item.get("estimated_line_pitch") is not None]
    pitch_confidences = [float(item.get("line_pitch_confidence", 0) or 0) for item in local_signals
                         if item.get("estimated_line_pitch") is not None]
    return {
        "text": record["text"], "unread": unread,
        "engine": f"HeOCR {engine_version} · {'קורא כתב יד' if reader_mode != 'print' else 'קורא דפוס להשוואה'}",
        "note": ("העמוד חולק לשורות באמצעות ניתוח תמונה מקומי, וכל שורה נשלחה בנפרד ל-HeOCR. "
                 + ("הופעל קורא כתב היד המובנה." if reader_mode != "print" else "קורא כתב היד כובה; זהו מסלול בסיס להשוואה בלבד." )
                 + " חלוקת השורות ניסיונית ויש לבדוק כל שורה מול התמונה המקורית."),
        "block_count": len(blocks), "line_count": total_lines,
        "page_count": len(pages), "record": record,
        "segmentation_diagnostics": segmentation_diagnostics,
        "handwriting_summary": {
            "pages": len(pages), "lines_detected": sum(int((p.get("signals", {}).get("handwriting_local", {}) or {}).get("lines_detected", 0)) for p in pages),
            "lines_read": sum(1 for b in blocks if str(b.get("text") or "").strip()),
            "lines_unread": sum(1 for b in blocks if not str(b.get("text") or "").strip()),
            "avg_ink_coverage": round(sum(float((p.get("signals", {}).get("handwriting_local", {}) or {}).get("ink_coverage", 0)) for p in pages) / max(1, len(pages)), 4),
            "avg_line_pitch_pixels": round(sum(pitch_values) / len(pitch_values), 1) if pitch_values else None,
            "avg_line_pitch_confidence": round(sum(pitch_confidences) / len(pitch_confidences), 4) if pitch_confidences else None,
        },
        "handwriting_segmentation": "deskew-rule-removal-page-gutter-lines-v5-pitch-aware",
    }
