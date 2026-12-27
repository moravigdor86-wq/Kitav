from __future__ import annotations

import json
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

OUT = Path("out/loc_wdl11365_probe")
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://www.loc.gov/resource/gdcwdl.wdl_11365/"
PAGES = [5, 10, 20, 30, 50, 80, 120, 160, 200, 240, 280, 320, 360, 400]
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "KITAV research diagnostic/1.0 (public manuscript layout evaluation)"})


def walk(value, prefix="$"):
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}"
            if isinstance(child, str) and child.startswith(("http://", "https://", "//")):
                found.append({"path": path, "url": child})
            found.extend(walk(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(walk(child, f"{prefix}[{index}]"))
    return found


def get_json(url):
    response = SESSION.get(url, timeout=60)
    response.raise_for_status()
    return response.json()


def main():
    report = {
        "source_item": "https://www.loc.gov/item/2021667536/",
        "source_resource": BASE,
        "pages_probed": PAGES,
        "pages": [],
        "status": "metadata_probe_only",
    }
    for page_no in PAGES:
        url = f"{BASE}?sp={page_no}&fo=json"
        entry = {"sequence_page": page_no, "request_url": url}
        try:
            data = get_json(url)
            raw_path = OUT / f"resource_{page_no:03d}.json"
            raw_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            entry["top_level_keys"] = sorted(data.keys()) if isinstance(data, dict) else []
            entry["urls"] = walk(data)[:80]
            entry["resource"] = data.get("resource", {})
            entry["page"] = data.get("page", [])
            entry["files"] = data.get("files", [])
            entry["raw_json"] = raw_path.name
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
        report["pages"].append(entry)
        time.sleep(0.4)

    (OUT / "probe_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"],
        "page_results": [
            {
                "sequence_page": p["sequence_page"],
                "top_level_keys": p.get("top_level_keys", []),
                "url_count": len(p.get("urls", [])),
                "url_sample": p.get("urls", [])[:8],
                "resource": p.get("resource", {}),
                "page": p.get("page", []),
                "error": p.get("error"),
            }
            for p in report["pages"]
        ]
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
