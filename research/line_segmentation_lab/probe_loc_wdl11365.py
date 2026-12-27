# -*- coding: utf-8 -*-
"""Download an official LOC manuscript preview and run REG-01 diagnostically.

The temporary image and overlay are written only to an Actions artifact. No page
image is committed to the repository. This is a research diagnostic, not
human-verified ground truth and not a product acceptance test.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw
from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "line_segmentation_lab"))
from reg_01_regions import detect_page_regions

OUT = Path("out/loc_wdl11365_probe")
URL = (
    "https://tile.loc.gov/image-services/iiif/service:gdc:gdcwdl:wd:l_:11:36:5:"
    "wdl_11365:988478_0010/full/pct:25/0/default.jpg"
)
PAGE_SEQUENCE = 10
CHUNK_BYTES = 16 * 1024
MAX_ATTEMPTS = 5
GLYPH_HEIGHT_PX = 8
VERTICAL_BINS = 24
SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "KITAV research preview/1.0 (Library of Congress public digital collection)"
})


def fetch_range(start: int, end: int) -> tuple[int, int, int | None, bytes]:
    headers = {"Range": f"bytes={start}-{end}"}
    response = SESSION.get(URL, headers=headers, timeout=(15, 30), stream=True)
    response.raise_for_status()
    content = bytearray()
    try:
        for block in response.iter_content(chunk_size=8192):
            if block:
                content.extend(block)
    finally:
        response.close()

    if response.status_code == 206:
        content_range = response.headers.get("Content-Range", "")
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range.strip())
        if not match:
            raise RuntimeError(f"Invalid Content-Range: {content_range!r}")
        actual_start, actual_end, total = map(int, match.groups())
        if actual_start != start or actual_end > end or len(content) != actual_end - actual_start + 1:
            raise RuntimeError(
                f"Range mismatch: requested {start}-{end}, received "
                f"{content_range}, bytes={len(content)}"
            )
        return actual_start, actual_end, total, bytes(content)

    if response.status_code == 200 and start == 0:
        content_length = response.headers.get("Content-Length")
        if content_length and len(content) == int(content_length):
            return 0, len(content) - 1, len(content), bytes(content)
        raise RuntimeError(
            f"Server ignored Range but returned incomplete body: "
            f"bytes={len(content)}, content-length={content_length!r}"
        )

    raise RuntimeError(
        f"Server did not honor byte range {start}-{end}: HTTP {response.status_code}"
    )


def download_resumable() -> bytes:
    assembled = bytearray()
    total_size: int | None = None
    offset = 0

    while total_size is None or offset < total_size:
        requested_end = offset + CHUNK_BYTES - 1
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                start, end, total, chunk = fetch_range(offset, requested_end)
                if start == 0 and end + 1 == len(chunk) and total == len(chunk):
                    return chunk
                if total is None:
                    raise RuntimeError("Missing total size in partial response")
                if total_size is not None and total != total_size:
                    raise RuntimeError(
                        f"Resource size changed during download: {total_size} -> {total}"
                    )
                total_size = total
                expected = min(CHUNK_BYTES, total_size - offset)
                if len(chunk) != expected:
                    raise RuntimeError(
                        f"Short range at {offset}: got {len(chunk)}, expected {expected}"
                    )
                assembled.extend(chunk)
                offset = end + 1
                print(f"Download progress: {offset}/{total_size} bytes")
                break
            except (ChunkedEncodingError, ConnectionError, Timeout, RuntimeError) as exc:
                last_error = exc
                print(
                    f"Transfer retry at byte {offset}, attempt "
                    f"{attempt}/{MAX_ATTEMPTS}: {type(exc).__name__}: {exc}"
                )
                time.sleep(1.5 * attempt)
        else:
            raise RuntimeError(f"Could not recover byte range at {offset}: {last_error}")

    return bytes(assembled)


def otsu_threshold(gray: np.ndarray) -> int:
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    levels = np.arange(256, dtype=np.float64)
    total = float(histogram.sum())
    cumulative_weight = np.cumsum(histogram)
    cumulative_sum = np.cumsum(histogram * levels)
    total_sum = float(cumulative_sum[-1])
    foreground_weight = total - cumulative_weight
    valid = (cumulative_weight > 0) & (foreground_weight > 0)
    variance = np.zeros(256, dtype=np.float64)
    mean_background = cumulative_sum[valid] / cumulative_weight[valid]
    mean_foreground = (
        (total_sum - cumulative_sum[valid]) / foreground_weight[valid]
    )
    variance[valid] = (
        cumulative_weight[valid] * foreground_weight[valid]
        * (mean_background - mean_foreground) ** 2
    )
    return int(np.argmax(variance))


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    image_bytes = download_resumable()
    if image_bytes[:2] != bytes.fromhex("ffd8") or not image_bytes.endswith(bytes.fromhex("ffd9")):
        raise RuntimeError(
            f"Downloaded data is not a complete JPEG: {len(image_bytes)} bytes"
        )

    filename = f"page_{PAGE_SEQUENCE:03d}_25pct.jpg"
    image_path = OUT / filename
    image_path.write_bytes(image_bytes)

    with Image.open(image_path) as opened:
        rgb = opened.convert("RGB")
        gray = np.asarray(rgb.convert("L"), dtype=np.uint8)

    threshold = otsu_threshold(gray)
    mask = np.ascontiguousarray((gray <= threshold).astype(np.uint8))
    mask.setflags(write=False)
    mask_hash_before = hashlib.sha256(mask.tobytes(order="C")).hexdigest()

    result = detect_page_regions(
        mask,
        glyph_height_px=GLYPH_HEIGHT_PX,
        vertical_bins=VERTICAL_BINS,
    )

    mask_hash_after = hashlib.sha256(mask.tobytes(order="C")).hexdigest()
    if mask_hash_after != mask_hash_before:
        raise RuntimeError("REG-01 changed the read-only analysis mask")

    overlay = rgb.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")
    for region in result.get("regions", []):
        x0, y0, x1, y1 = region["bbox"]
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(20, 180, 70, 230), width=3)
    for candidate in result.get("candidates", []):
        x0, y0, x1, y1 = candidate["bbox"]
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(245, 150, 10, 240), width=4)
    selected = result.get("selected_gutter")
    if selected:
        x0, _, x1, _ = selected["bbox"]
        draw.rectangle((x0, 0, x1 - 1, gray.shape[0] - 1), fill=(245, 150, 10, 45))

    overlay_path = OUT / "reg01_overlay.png"
    overlay.save(overlay_path)

    report = {
        "status": "PUBLIC_MANUSCRIPT_DIAGNOSTIC_NOT_GROUND_TRUTH",
        "item": "https://www.loc.gov/item/2021667536/",
        "resource": "https://www.loc.gov/resource/gdcwdl.wdl_11365/",
        "catalog_reference": {
            "title": "Torah with Haftarah Selections",
            "date": 1485,
            "script": "Yemenite square",
            "columns_per_page": 2,
            "lines_per_column": 25,
            "annotations": "Full vocalization, accentuation, and Masorah annotations",
        },
        "page_sequence": PAGE_SEQUENCE,
        "image_id": "988478_0010",
        "source_url": URL,
        "image": {
            "filename": filename,
            "dimensions": [int(rgb.width), int(rgb.height)],
            "bytes": len(image_bytes),
            "sha256": hashlib.sha256(image_bytes).hexdigest(),
            "scale": "25 percent derivative from official LOC IIIF source",
        },
        "binarization": {
            "method": "Pillow grayscale + NumPy global Otsu",
            "threshold": threshold,
            "analysis_mask_sha256_before": mask_hash_before,
            "analysis_mask_sha256_after": mask_hash_after,
            "mask_read_only": True,
        },
        "detector_parameters": {
            "glyph_height_px": GLYPH_HEIGHT_PX,
            "vertical_bins": VERTICAL_BINS,
            "ruleset": "REG-01-draft-0.1",
        },
        "evaluation": {
            "expected_body_columns_from_catalog": 2,
            "catalog_expectation_is_human_ground_truth": False,
            "status": "DIAGNOSTIC_ONLY_NO_MANUAL_REGION_ANNOTATION",
        },
        "source_image_committed_to_repository": False,
        "overlay": overlay_path.name,
        "detector_result": result,
    }
    (OUT / "preview_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + chr(10),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
