# -*- coding: utf-8 -*-
"""Download one official LOC manuscript preview using byte-range recovery.

The temporary image is written only to an Actions artifact. No page image is
committed to the repository. This is a suitability diagnostic, not ground truth.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import requests
from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout

OUT = Path("out/loc_wdl11365_probe")
URL = (
    "https://tile.loc.gov/image-services/iiif/service:gdc:gdcwdl:wd:l_:11:36:5:"
    "wdl_11365:988478_0010/full/pct:25/0/default.jpg"
)
PAGE_SEQUENCE = 10
CHUNK_BYTES = 16 * 1024
MAX_ATTEMPTS = 5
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
        # Some servers ignore Range and return the complete image.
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
                    # Server ignored Range but returned the full, complete JPEG.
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
    (OUT / filename).write_bytes(image_bytes)
    report = {
        "status": "PREVIEW_ONLY_NOT_GROUND_TRUTH",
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
        "preview_scale": "25 percent",
        "source_url": URL,
        "filename": filename,
        "bytes": len(image_bytes),
        "sha256": hashlib.sha256(image_bytes).hexdigest(),
        "download_method": "HTTP byte ranges with retry and complete-JPEG validation",
        "human_ground_truth": False,
        "source_committed_to_repository": False,
    }
    (OUT / "preview_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + chr(10),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
