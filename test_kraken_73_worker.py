from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from engines.kraken_73_worker import load_line_manifest


class Kraken73WorkerManifestTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "crops").mkdir()
        for name in ("line1.png", "line2.png"):
            (self.root / "crops" / name).write_bytes(b"synthetic crop")

    def tearDown(self):
        self.temporary.cleanup()

    def _manifest(self, lines):
        path = self.root / "manifest.json"
        path.write_text(json.dumps({
            "schema": "kitav_kraken_73_line_manifest.v1",
            "source_sha256": "a" * 64,
            "segmentation_engine": "kitav_hybrid_multiview_curved_v2",
            "lines": lines,
        }), encoding="utf-8")
        return path

    def test_manifest_sorts_contiguous_lines_and_resolves_local_paths(self):
        manifest = self._manifest([
            {"index": 2, "crop": "crops/line2.png", "bbox": [0, 20, 100, 40]},
            {"index": 1, "crop": "crops/line1.png", "bbox": [0, 0, 100, 20]},
        ])
        payload, rows = load_line_manifest(manifest, self.root)
        self.assertEqual(payload["source_sha256"], "a" * 64)
        self.assertEqual([row["index"] for row in rows], [1, 2])
        self.assertEqual(rows[0]["crop_path"], (self.root / "crops" / "line1.png").resolve())

    def test_manifest_rejects_paths_outside_the_kitav_root(self):
        with tempfile.TemporaryDirectory() as outside_directory:
            outside = Path(outside_directory) / "outside.png"
            outside.write_bytes(b"outside")
            manifest = self._manifest([
                {"index": 1, "crop": str(outside), "bbox": [0, 0, 100, 20]},
            ])
            with self.assertRaisesRegex(ValueError, "escapes"):
                load_line_manifest(manifest, self.root)

    def test_manifest_rejects_duplicate_or_non_contiguous_indices(self):
        manifest = self._manifest([
            {"index": 1, "crop": "crops/line1.png", "bbox": [0, 0, 100, 20]},
            {"index": 1, "crop": "crops/line2.png", "bbox": [0, 20, 100, 40]},
        ])
        with self.assertRaisesRegex(ValueError, "unique"):
            load_line_manifest(manifest, self.root)

    def test_manifest_rejects_invalid_geometry(self):
        manifest = self._manifest([
            {"index": 1, "crop": "crops/line1.png", "bbox": [0, 0, 0, 20]},
        ])
        with self.assertRaisesRegex(ValueError, "bbox"):
            load_line_manifest(manifest, self.root)


if __name__ == "__main__":
    unittest.main()
