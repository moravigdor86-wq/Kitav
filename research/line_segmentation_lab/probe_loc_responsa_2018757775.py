# -*- coding: utf-8 -*-
"""Inspect and sample the Library of Congress responsa manuscript LC Hebr. Ms 157.

The item JSON / IIIF manifest is fetched at runtime. A small fixed set of folios
is processed with one unchanged REG-01 configuration. Images are kept only in a
short-lived Actions artifact; no scan is committed to the repository.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "line_segmentation_lab"))
from reg_01_regions import detect_page_regions

OUT = Path("out/loc_responsa_2018757775")
ITEM_URL = "https://www.loc.gov/item/2018757775/"
ITEM_JSON_URL = "https://www.loc.gov/item/2018757775/?fo=json"
MANIFEST_URLS = [
    "https://www.loc.gov/item/2018757775/manifest.json",
    "https://www.loc.gov/item/2018757775/?fo=json&at=iiif-manifest",
]
PAGE_COUNT_EXPECTED = 34
SAMPLE_INDICES = [0, 1, 2, 3]
GLYPH_HEIGHT_PX = 8
VERTICAL_BINS = 24
SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "KITAV research diagnostic/1.0 (Library of Congress public manuscript)",
    "Accept": "application/json, image/jpeg, */*",
})
retry_policy = Retry(
    total=6,
    connect=6,
    read=6,
    status=6,
    backoff_factor=1.0,
    status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=frozenset({"GET"}),
    respect_retry_after_header=True,
)
SESSION.mount("https://", HTTPAdapter(max_retries=retry_policy))


def get_json(url: str) -> dict:
    response = SESSION.get(url, timeout=(20, 60))
    response.raise_for_status()
    return response.json()


def walk_strings(value, path="$"):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from walk_strings(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from walk_strings(child, f"{path}[{index}]")
    elif isinstance(value, str):
        yield path, value


def label_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("en", "@value", "none"):
            if key in value:
                return label_text(value[key])
        for child in value.values():
            if isinstance(child, list) and child:
                return label_text(child[0])
            if isinstance(child, str):
                return child
    if isinstance(value, list) and value:
        return label_text(value[0])
    return ""


def canvas_image_url(canvas: dict) -> tuple[str | None, str]:
    # IIIF Presentation 2
    images = canvas.get("images", [])
    if images:
        resource = images[0].get("resource", {})
        service = resource.get("service", {})
        if isinstance(service, list):
            service = service[0] if service else {}
        service_id = service.get("@id") or service.get("id")
        if service_id:
            return service_id.rstrip("/") + "/full/pct:25/0/default.jpg", str(
                resource.get("@id", "")
            )
        direct = resource.get("@id") or resource.get("id")
        if direct and str(direct).lower().endswith((".jpg", ".jpeg", ".png")):
            return str(direct), str(direct)

    # IIIF Presentation 3
    for annotation_page in canvas.get("items", []):
        for annotation in annotation_page.get("items", []):
            body = annotation.get("body", {})
            if isinstance(body, list):
                body = body[0] if body else {}
            service = body.get("service", [])
            if isinstance(service, dict):
                service = [service]
            if service:
                service_id = service[0].get("id") or service[0].get("@id")
                if service_id:
                    return service_id.rstrip("/") + "/full/pct:25/0/default.jpg", str(
                        body.get("id", "")
                    )
            direct = body.get("id") or body.get("@id")
            if direct and str(direct).lower().endswith((".jpg", ".jpeg", ".png")):
                return str(direct), str(direct)

    return None, ""


def extract_canvases(manifest: dict) -> list[dict]:
    if manifest.get("sequences"):
        return list(manifest["sequences"][0].get("canvases", []))
    if manifest.get("items"):
        return list(manifest.get("items", []))
    return []


def candidate_manifests(record: dict) -> list[str]:
    found = []
    for path, text in walk_strings(record):
        if "manifest" in path.lower() or "iiif" in path.lower():
            if text.startswith("http") and ("manifest" in text.lower() or "iiif" in text.lower()):
                found.append(text)
    found.extend(MANIFEST_URLS)
    # preserve order and uniqueness
    return list(dict.fromkeys(found))


def get_manifest(record: dict) -> tuple[dict, str]:
    errors = []
    for url in candidate_manifests(record):
        try:
            payload = get_json(url)
            if extract_canvases(payload):
                return payload, url
            errors.append(f"{url}: JSON had no canvases")
        except Exception as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "Could not retrieve a IIIF manifest with canvases. Tried: "
        + " | ".join(errors)
    )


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
    OUT.mkdir(parents=True, exist_ok=True)
    record_error = None
    try:
        record = get_json(ITEM_JSON_URL)
    except Exception as exc:
        # The Library of Congress item API occasionally returns 503 while
        # IIIF image services remain available. The manifest is authoritative
        # for page canvases, so a record API outage must not block that path.
        record = {}
        record_error = f"{type(exc).__name__}: {exc}"
        print(f"Item JSON unavailable; trying IIIF manifest directly: {record_error}")

    manifest, manifest_url = get_manifest(record)
    canvases = extract_canvases(manifest)
    if len(canvases) < 4:
        raise RuntimeError(f"Expected at least 4 canvases, found {len(canvases)}")

    manifest_path = OUT / "manifest_metadata.json"
    manifest_meta = {
        "manifest_url": manifest_url,
        "manifest_id": manifest.get("@id") or manifest.get("id"),
        "label": label_text(manifest.get("label")),
        "canvas_count": len(canvases),
        "api_item_url": ITEM_JSON_URL,
        "record_keys": sorted(record.keys()),
        "record_title": record.get("title"),
        "record_dates": record.get("date"),
        "record_api_error": record_error,
    }
    manifest_path.write_text(
        json.dumps(manifest_meta, ensure_ascii=False, indent=2) + chr(10),
        encoding="utf-8",
    )

    page_reports = []
    thumbs = []
    for index in SAMPLE_INDICES:
        canvas = canvases[index]
        image_url, resource_id = canvas_image_url(canvas)
        if not image_url:
            raise RuntimeError(
                f"No image URL found for canvas {index}: "
                f"{json.dumps(canvas, ensure_ascii=False)[:2000]}"
            )
        response = SESSION.get(image_url, timeout=(20, 90))
        response.raise_for_status()
        image_bytes = response.content
        if image_bytes[:2] != bytes.fromhex("ffd8") or not image_bytes.endswith(bytes.fromhex("ffd9")):
            raise RuntimeError(
                f"Canvas {index} is not a complete JPEG ({len(image_bytes)} bytes)"
            )
        filename = f"canvas_{index + 1:02d}_25pct.jpg"
        image_path = OUT / filename
        image_path.write_bytes(image_bytes)
        with Image.open(image_path) as opened:
            rgb = opened.convert("RGB")
            gray = np.asarray(rgb.convert("L"), dtype=np.uint8)

        threshold = otsu_threshold(gray)
        mask = np.ascontiguousarray((gray <= threshold).astype(np.uint8))
        mask.setflags(write=False)
        mask_before = hashlib.sha256(mask.tobytes(order="C")).hexdigest()
        result = detect_page_regions(
            mask,
            glyph_height_px=GLYPH_HEIGHT_PX,
            vertical_bins=VERTICAL_BINS,
        )
        mask_after = hashlib.sha256(mask.tobytes(order="C")).hexdigest()
        if mask_before != mask_after:
            raise RuntimeError(f"REG-01 modified canvas {index + 1} mask")
        if result["source_ink_pixels"] != result["assigned_ink_pixels"]:
            raise RuntimeError(f"Ink-accounting failure on canvas {index + 1}")
        if not result["source_preserved"]:
            raise RuntimeError(f"Source-preservation failure on canvas {index + 1}")

        overlay = rgb.copy()
        draw = ImageDraw.Draw(overlay, "RGBA")
        for region in result.get("regions", []):
            x0, y0, x1, y1 = region["bbox"]
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(20, 180, 70, 230), width=3)
        for candidate in result.get("candidates", []):
            x0, y0, x1, y1 = candidate["bbox"]
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(245, 150, 10, 240), width=4)
        overlay_name = f"reg01_overlay_canvas_{index + 1:02d}.png"
        overlay.save(OUT / overlay_name)

        page_label = label_text(canvas.get("label")) or f"Canvas {index + 1}"
        page_reports.append({
            "canvas_index": index,
            "canvas_label": page_label,
            "canvas_id": canvas.get("@id") or canvas.get("id"),
            "image_url": image_url,
            "image_resource_id": resource_id,
            "image": {
                "filename": filename,
                "dimensions": [int(rgb.width), int(rgb.height)],
                "bytes": len(image_bytes),
                "sha256": hashlib.sha256(image_bytes).hexdigest(),
            },
            "binarization": {
                "method": "Pillow grayscale + NumPy global Otsu",
                "threshold": threshold,
                "mask_sha256_before": mask_before,
                "mask_sha256_after": mask_after,
                "read_only": True,
            },
            "detector_result": result,
            "overlay": overlay_name,
        })
        thumb = rgb.copy()
        thumb.thumbnail((340, 430))
        thumbs.append((page_label, thumb))
        print(json.dumps({
            "canvas": index + 1,
            "label": page_label,
            "dimensions": [int(rgb.width), int(rgb.height)],
            "status": result["status"],
            "reason": result["reason"],
            "candidate_count": len(result["candidates"]),
            "ink_pixels": result["source_ink_pixels"],
            "assigned_ink_pixels": result["assigned_ink_pixels"],
            "source_preserved": result["source_preserved"],
        }, ensure_ascii=False))
        time.sleep(0.5)

    contact = Image.new("RGB", (len(thumbs) * 360, 480), "white")
    draw = ImageDraw.Draw(contact)
    for i, (label, thumb) in enumerate(thumbs):
        x = i * 360 + 10
        contact.paste(thumb, (x, 38))
        draw.text((x, 10), label[:45], fill="black")
    contact.save(OUT / "source_contact_sheet.jpg", quality=92)

    report = {
        "status": "LOC_RESPONSA_MULTI_PAGE_DIAGNOSTIC_NOT_GROUND_TRUTH",
        "item": ITEM_URL,
        "catalog": {
            "title": "Fragments from responsa",
            "date": "14th century",
            "call_number": "LC Hebr. Ms 157",
            "language": "Hebrew",
            "script": "Sephardic semi-cursive",
            "contents": "Fragments from a collection of responsa by Solomon ibn Adret",
            "page_count_catalog_sequence": PAGE_COUNT_EXPECTED,
            "rights": (
                "Library of Congress states the contents are public domain or "
                "have no known copyright restrictions and are free to use and reuse"
            ),
            "credit_line": (
                "Library of Congress, African and Middle East Division, "
                "Hebraic Section Manuscript Collection"
            ),
        },
        "manifest": manifest_meta,
        "shared_detector_parameters": {
            "glyph_height_px": GLYPH_HEIGHT_PX,
            "vertical_bins": VERTICAL_BINS,
            "ruleset": "REG-01-draft-0.1",
        },
        "pages": page_reports,
        "status_limits": [
            "Catalog metadata is not human-verified region ground truth.",
            "Only four canvases were sampled in this diagnostic.",
            "No image or derivative is committed to the repository.",
            "No CER/WER or region-IoU score was calculated.",
        ],
    }
    (OUT / "multi_page_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + chr(10),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
