#!/usr/bin/env python3
"""Syntax-check the standalone offline annotation tool JavaScript."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "kitav_engine" / "evaluation" / "annotate.html"

def main() -> int:
    source = HTML.read_text(encoding="utf-8")
    open_tag = "<script>"
    close_tag = "</script>"
    start = source.find(open_tag)
    if start < 0:
        raise RuntimeError("No inline script element was found")
    script_start = start + len(open_tag)
    end = source.find(close_tag, script_start)
    if end < 0 or source.find(open_tag, script_start) >= 0:
        raise RuntimeError("Expected exactly one complete inline script element")
    script = source[script_start:end]
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Node.js is required for the offline annotator syntax check")
    with tempfile.TemporaryDirectory(prefix="kitav-annotator-") as temporary:
        script_path = Path(temporary) / "annotate.js"
        script_path.write_text(script, encoding="utf-8")
        result = subprocess.run([node, "--check", str(script_path)], check=False, capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError((result.stdout or "") + (result.stderr or ""))
    print("Offline annotation tool JavaScript syntax: OK")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
