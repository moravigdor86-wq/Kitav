# -*- coding: utf-8 -*-
"""One-page REG-01 diagnostic: OPenn CAJS Rar Ms 473 (Izmir ketubah, 1931).

The source image is fetched at runtime and stored only in a short-lived
GitHub Actions artifact. No scan or derivative is committed to the repository.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "line_segmentation_lab"))
from reg_01_regions import detect_page_regions

OUT = Path("out/openn_cajs_rar_ms473")
SOURCE_URL = (
    "https://openn.library.upenn.edu/Data/0002/kcajs_rar_ms473/"
    "data/web/10331_0000_web.jpg"
)
ITEM_URL = "https://openn.library.upenn.edu/Data/0002/html/kcajs_rar_ms473.html"
CATALOG_URL = "https://colenda.library.upenn.edu/catalog/81431-p3542jf9g"
GLYPH_HEIGHT_PX = 8
VERTICAL_BINS = 24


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
    response = requests.get(
        SOURCE_URL,
        headers={"User-Agent": "KITAV research diagnostic/1.0"},
        timeout=(20, 90),
    )
    response.raise_for_status()
    image_bytes = response.content
    if (
        image_bytes[:2] != bytes.fromhex("ffd8")
        or not image_bytes.endswith(bytes.fromhex("ffd9"))
    ):
        raise RuntimeError(
            f"OPenn response is not a complete JPEG: {len(image_bytes)} bytes"
        )

    source_path = OUT / "cajs_rar_ms473_folio1r_web.jpg"
    source_path.write_bytes(image_bytes)

    with Image.open(source_path) as opened:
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
        raise RuntimeError("REG-01 modified the read-only analysis mask")
    if result["source_ink_pixels"] != result["assigned_ink_pixels"]:
        raise RuntimeError("REG-01 lost or duplicated source ink")
    if not result["source_preserved"]:
        raise RuntimeError("REG-01 source preservation check failed")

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
    overlay_path = OUT / "reg01_overlay.png"
    overlay.save(overlay_path)

    report = {
        "status": "PUBLIC_DOMAIN_MARK_SOURCE_DIAGNOSTIC_NOT_GROUND_TRUTH",
        "source": {
            "repository": "OPenn / University of Pennsylvania Libraries",
            "item": "CAJS Rar Ms 473 — Ketubah, Izmir",
            "date": 1931,
            "item_url": ITEM_URL,
            "catalog_url": CATALOG_URL,
            "image_url": SOURCE_URL,
            "folio": "1r",
            "image_filename": source_path.name,
            "image_dimensions": [int(rgb.width), int(rgb.height)],
            "image_bytes": len(image_bytes),
            "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
            "license_at_openn": (
                "Public Domain Mark — OPenn item page says images and content "
                "are free of known copyright restrictions"
            ),
            "colenda_rights_label": "NoC-US",
            "rights_handling": (
                "Research artifact only; no image or derivative committed "
                "to the public repository"
            ),
        },
        "document_features": {
            "genre": "Ketubah / Jewish marriage contract",
            "handwritten_script": "Sephardic semi-cursive",
            "languages": ["Hebrew", "Aramaic", "Turkish"],
            "mixed_content": (
                "Printed ketubah form, handwritten text, names, date, "
                "signatures, stamps, and decorative square Hebrew lettering"
            ),
            "catalog_description_is_ground_truth": False,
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
            "status": "DIAGNOSTIC_ONLY_NO_MANUAL_REGION_ANNOTATION",
            "note": (
                "Mixed printed/manuscript layout is intentional; this page "
                "does not establish pure-handwriting HTR accuracy."
            ),
        },
        "source_image_committed_to_repository": False,
        "overlay": overlay_path.name,
        "detector_result": result,
    }
    (OUT / "preview_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + chr(10),
        encoding="utf-8",
    )
    print(json.dumps({
        "source": report["source"]["item"],
        "dimensions": report["source"]["image_dimensions"],
        "status": result["status"],
        "reason": result["reason"],
        "candidate_count": len(result["candidates"]),
        "review_reasons": result["review_reasons"],
        "ink_pixels": result["source_ink_pixels"],
        "assigned_ink_pixels": result["assigned_ink_pixels"],
        "source_preserved": result["source_preserved"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
