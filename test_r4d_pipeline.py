# -*- coding: utf-8 -*-
"""Tests for the R4d+A1+R3h metadata and model verification gate."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("kitav_r4d_worker", ROOT / "engines" / "r4d_worker.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class R4DPipelineTests(unittest.TestCase):
    def test_archival_models_manifest_is_not_publicly_downloadable(self):
        data = json.loads((ROOT / "kitav_engine" / "archival_models.json").read_text(encoding="utf-8"))
        models = {x["id"]: x for x in data["models"]}
        self.assertEqual(set(models), {"r4d", "a1", "r3h"})
        self.assertEqual(data["pipeline"]["kraken_version"], "7.0.2")
        self.assertEqual(data["schema"], "kitav_lab.archival_models.v1")
        self.assertEqual(data["pipeline"]["reading_order_classes"], "region")
        for item in models.values():
            self.assertEqual(len(item["sha256"]), 64)
            self.assertEqual(item["publication_status"], "unpublished")
            self.assertEqual(item["weight_access"], "private_storage")
            self.assertFalse(item["downloadable_from_archival_doi"])

    def test_missing_model_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "models"
            model_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                MODULE.verify_models(model_dir, ROOT / "kitav_engine" / "archival_models.json")

    def test_model_file_hash_and_size_are_verified(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b"example model bytes"
            (root / "a.bin").write_bytes(payload)
            manifest = {"models": [{"id": "a", "filename": "a.bin", "size_bytes": len(payload),
                                     "sha256": hashlib.sha256(payload).hexdigest()}]}
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            verified = MODULE.verify_models(root, manifest_path)
            self.assertTrue(verified["a"]["verified"])
            (root / "a.bin").write_bytes(payload + b"x")
            with self.assertRaises(ValueError):
                MODULE.verify_models(root, manifest_path)

    def test_pipeline_uses_python_api_and_region_order_with_mock_cli(self):
        import hashlib, json, tempfile
        from unittest.mock import patch
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            model_dir = base / "models"; model_dir.mkdir()
            items = []
            for key, filename in (("r4d", "r4d.bin"), ("a1", "a1.bin"), ("r3h", "r3h.bin")):
                payload = (key + "-model").encode()
                path = model_dir / filename; path.write_bytes(payload)
                items.append({"id": key, "filename": filename, "size_bytes": len(payload),
                              "sha256": hashlib.sha256(payload).hexdigest()})
            manifest_path = base / "manifest.json"
            manifest_path.write_text(json.dumps({"models": items}), encoding="utf-8")
            image = base / "page.png"; image.write_bytes(b"image")
            output = base / "out"

            def fake_run(command, **kwargs):
                geometry_path = Path(command[command.index("--geometry-output") + 1])
                prediction_path = Path(command[3])
                geometry_path.write_text(json.dumps({"lines": [{"order": 0,
                    "polygon": [[1, 1], [20, 1], [20, 10], [1, 10]]}]}), encoding="utf-8")
                prediction_path.write_text(json.dumps({"text": "dummy"}), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="ok", stderr="")

            with patch.object(MODULE.shutil, "which", return_value="heocr-engine"), \
                 patch.object(MODULE.subprocess, "run", side_effect=fake_run), \
                 patch.object(MODULE.importlib.metadata, "version", side_effect=lambda name: {
                     "kraken": "7.0.2", "heocr-engine": "0.2.0"}[name]):
                result = MODULE.run_pipeline(image, output, model_dir, manifest_path, "cpu")

            self.assertEqual(result["status"], "success")
            self.assertEqual(result["line_count"], 1)
            self.assertIn("--api", result["command"])
            self.assertIn("python", result["command"])
            self.assertIn("--reading-order-classes", result["command"])
            self.assertIn("region", result["command"])
            self.assertTrue((output / "geometry.json").is_file())



if __name__ == "__main__":
    unittest.main()
