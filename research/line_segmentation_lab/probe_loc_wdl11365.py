# -*- coding: utf-8 -*-
"""Run a same-configuration REG-01 diagnostic on four LOC manuscript pages.

Downloaded derivatives and overlays are stored only in a short-lived Actions
artifact. No manuscript image is committed to the repository. This is a
research diagnostic, not human-verified ground truth or product acceptance.
"""
from __future__ import annotations

import hashlib
import json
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
BASE = (
    "https://tile.loc.gov/image-services/iiif/service:gdc:gdcwdl:wd:l_:11:36:5:"
    "wdl_11365"
)
PAGES = {
    10: "988478_0010",
    120: "988588_0120",
    200: "988669_0200",
    280: "988749_0280",
}
CHUNK_BYTES = 16 * 1024
MAX_ATTEMPTS = 5
GLYPH_HEIGHT_PX = 8
VERTICAL_BINS = 24
SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "KITAV research preview/1.0 (Library of Congress public digital collection)"
})


def fetch_range(url: str, start: int, end: int) -> tuple[int, int, int | None, bytes]:
    response = SESSION.get(
        url,
        headers={"Range": f"bytes={start}-{end}"},
        timeout=(15, 30),
        stream=True,
    )
    response.raise_for_status()
    content = bytearray()
    try:
        for block in response.iter_content(chunk_size=8192):
            if block:
                content.extend(block)
    finally:
        response.close()

    if response.status_code == 206:
        content_range = response.headers.get("Content-Range", "").strip()
        if not content_range.startswith("bytes ") or "/" not in content_range:
            raise RuntimeError(f"Invalid Content-Range: {content_range!r}")
        byte_part, total_part = content_range[6:].split("/", 1)
        if "-" not in byte_part:
            raise RuntimeError(f"Invalid Content-Range: {content_range!r}")
        start_part, end_part = byte_part.split("-", 1)
        actual_start, actual_end, total = (
            int(start_part), int(end_part), int(total_part)
        )
        if (
            actual_start != start
            or actual_end > end
            or len(content) != actual_end - actual_start + 1
        ):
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


def download_resumable(url: str, page_number: int) -> bytes:
    assembled = bytearray()
    total_size: int | None = None
    offset = 0

    while total_size is None or offset < total_size:
        requested_end = offset + CHUNK_BYTES - 1
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                start, end, total, chunk = fetch_range(url, offset, requested_end)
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
                print(
                    f"Page {page_number}: download progress "
                    f"{offset}/{total_size} bytes"
                )
                break
            except (ChunkedEncodingError, ConnectionError, Timeout, RuntimeError) as exc:
                last_error = exc
                print(
                    f"Page {page_number}: retry at byte {offset}, "
                    f"attempt {attempt}/{MAX_ATTEMPTS}: "
                    f"{type(exc).__name__}: {exc}"
                )
                time.sleep(1.5 * attempt)
        else:
            raise RuntimeError(
                f"Could not recover page {page_number} at byte {offset}: {last_error}"
            )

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


def analyze_page(page_number: int, image_id: str) -> tuple[dict, Image.Image]:
    url = f"{BASE}:{image_id}/full/pct:25/0/default.jpg"
    image_bytes = download_resumable(url, page_number)
    if (
        image_bytes[:2] != bytes.fromhex("ffd8")
        or not image_bytes.endswith(bytes.fromhex("ffd9"))
    ):
        raise RuntimeError(
            f"Page {page_number}: downloaded data is not a complete JPEG "
            f"({len(image_bytes)} bytes)"
        )

    filename = f"page_{page_number:03d}_25pct.jpg"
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
        raise RuntimeError(f"REG-01 changed page {page_number}'s read-only mask")
    if result["source_ink_pixels"] != result["assigned_ink_pixels"]:
        raise RuntimeError(f"REG-01 lost or duplicated ink on page {page_number}")
    if not result["source_preserved"]:
        raise RuntimeError(f"REG-01 did not preserve page {page_number}'s mask")

    overlay = rgb.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")
    for region in result.get("regions", []):
        x0, y0, x1, y1 = region["bbox"]
        draw.rectangle(
            (x0, y0, x1 - 1, y1 - 1),
            outline=(20, 180, 70, 230),
            width=3,
        )
    for candidate in result.get("candidates", []):
        x0, y0, x1, y1 = candidate["bbox"]
        draw.rectangle(
            (x0, y0, x1 - 1, y1 - 1),
            outline=(245, 150, 10, 240),
            width=4,
        )
    selected = result.get("selected_gutter")
    if selected:
        x0, _, x1, _ = selected["bbox"]
        draw.rectangle(
            (x0, 0, x1 - 1, gray.shape[0] - 1),
            fill=(245, 150, 10, 45),
        )

    overlay_name = f"reg01_overlay_page_{page_number:03d}.png"
    overlay.save(OUT / overlay_name)

    page_report = {
        "page_sequence": page_number,
        "image_id": image_id,
        "source_url": url,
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
        "detector_result": result,
        "overlay": overlay_name,
    }
    print(json.dumps({
        "page": page_number,
        "status": result["status"],
        "reason": result["reason"],
        "candidate_count": len(result["candidates"]),
        "review_reasons": result["review_reasons"],
        "ink_pixels": result["source_ink_pixels"],
        "source_preserved": result["source_preserved"],
    }, ensure_ascii=False))
    return page_report, rgb


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    page_reports = []
    thumbnails = []

    for page_number, image_id in PAGES.items():
        page_report, source = analyze_page(page_number, image_id)
        page_reports.append(page_report)
        thumb = source.copy()
        thumb.thumbnail((360, 430))
        thumbnails.append((page_number, thumb))
        time.sleep(1.0)

    contact = Image.new("RGB", (len(thumbnails) * 380, 470), "white")
    draw = ImageDraw.Draw(contact)
    for index, (page_number, thumb) in enumerate(thumbnails):
        x = index * 380 + 10
        contact.paste(thumb, (x, 30))
        draw.text((x, 8), f"Page {page_number}", fill="black")
    contact.save(OUT / "source_contact_sheet.jpg", quality=92)

    summary = {
        "status": "MULTI_PAGE_RESEARCH_DIAGNOSTIC_NOT_GROUND_TRUTH",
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
        "shared_detector_parameters": {
            "glyph_height_px": GLYPH_HEIGHT_PX,
            "vertical_bins": VERTICAL_BINS,
            "ruleset": "REG-01-draft-0.1",
        },
        "binarization": "Per-page grayscale + global Otsu",
        "evaluation": {
            "catalog_expected_body_columns": 2,
            "catalog_expectation_is_human_ground_truth": False,
            "status": "DIAGNOSTIC_ONLY_NO_MANUAL_REGION_ANNOTATION",
        },
        "pages": page_reports,
        "source_images_committed_to_repository": False,
    }
    (OUT / "multi_page_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + chr(10),
        encoding="utf-8",
    )
    print(json.dumps({
        "overall_status": summary["status"],
        "pages": [
            {
                "page": p["page_sequence"],
                "status": p["detector_result"]["status"],
                "candidate_count": len(p["detector_result"]["candidates"]),
            }
            for p in page_reports
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
