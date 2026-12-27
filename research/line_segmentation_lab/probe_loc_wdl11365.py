# -*- coding: utf-8 -*-
"""Download low-resolution official LOC previews for four manuscript leaves.

The source scans are kept only in a short-lived Actions artifact. Nothing is
committed to the repository. This is a visual suitability probe, not an
annotation or REG-01 accuracy benchmark.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import requests

OUT = Path("out/loc_wdl11365_probe")
BASE = "https://tile.loc.gov/image-services/iiif/service:gdc:gdcwdl:wd:l_:11:36:5:wdl_11365"
PAGES = {
    10: "988478_0010",
    120: "988588_0120",
    200: "988669_0200",
    280: "988749_0280",
}
SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "KITAV research preview/1.0 (Library of Congress public digital collection)"
})


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    report = {
        "status": "PREVIEW_ONLY_NOT_GROUND_TRUTH",
        "item": "https://www.loc.gov/item/2021667536/",
        "resource": "https://www.loc.gov/resource/gdcwdl.wdl_11365/",
        "title": "Torah with Haftarah Selections",
        "date": 1485,
        "catalog_description": {
            "script": "Yemenite square",
            "columns_per_page": 2,
            "lines_per_column": 25,
            "annotations": "Full vocalization, accentuation, and Masorah annotations",
        },
        "preview_scale": "25 percent",
        "images": [],
    }

    for sequence_page, image_id in PAGES.items():
        url = f"{BASE}:{image_id}/full/pct:25/0/default.jpg"
        response = SESSION.get(url, timeout=(15, 60))
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if (
            "image/jpeg" not in content_type.lower()
            or response.content[:2] != bytes.fromhex("ffd8")
        ):
            raise RuntimeError(
                f"Unexpected response for page {sequence_page}: "
                f"content-type={content_type!r}, bytes={len(response.content)}, "
                f"header={response.content[:8].hex()}"
            )
        filename = f"page_{sequence_page:03d}.jpg"
        (OUT / filename).write_bytes(response.content)
        report["images"].append({
            "sequence_page": sequence_page,
            "image_id": image_id,
            "filename": filename,
            "url": url,
            "content_type": content_type,
            "bytes": len(response.content),
            "sha256": hashlib.sha256(response.content).hexdigest(),
        })
        time.sleep(2.0)

    (OUT / "preview_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + chr(10),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
