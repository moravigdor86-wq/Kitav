from pathlib import Path
import json
import re
import unittest

ROOT = Path(__file__).resolve().parent


class ModelIntegrityTests(unittest.TestCase):
    def test_archival_weights_are_not_advertised_as_downloadable(self):
        manifest = json.loads((ROOT / "kitav_engine" / "archival_models.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "kitav_lab.archival_models.v1")
        self.assertEqual({x["id"] for x in manifest["models"]}, {"r4d", "a1", "r3h"})
        for model in manifest["models"]:
            self.assertEqual(model["publication_status"], "unpublished")
            self.assertEqual(model["weight_access"], "private_storage")
            self.assertFalse(model["downloadable_from_archival_doi"])
            self.assertRegex(model["sha256"], r"^[0-9a-f]{64}$")

    def test_public_baselines_have_licence_and_reference_hash(self):
        manifest = json.loads((ROOT / "kitav_engine" / "public_kraken_baselines.json").read_text(encoding="utf-8"))
        models = {x["id"]: x for x in manifest["models"]}
        self.assertEqual(set(models), {"blla", "biblia_01"})
        for model in models.values():
            self.assertTrue(model["license"])
            self.assertRegex(model["sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(model["local_status"], "not_downloaded")

    def test_old_doi_downloader_fails_closed(self):
        script = (ROOT / "scripts" / "download_r4d_models_wsl.sh").read_text(encoding="utf-8")
        self.assertNotRegex(script, r"(?m)^\s*kraken\s+get\s+")
        self.assertIn("private storage", script)
        self.assertIn("exit 4", script)

    def test_tesseract_reference_hash_is_well_formed_without_bundling_weights(self):
        source = (ROOT / "בדיקת_תקינות_מודלים.py").read_text(encoding="utf-8")
        match = re.search(r"TESSDATA_SHA256\s*=\s*['\"]([0-9a-f]{64})['\"]", source)
        self.assertIsNotNone(match)
        # Public CI checks metadata only; the traineddata binary is installed locally by users.
        self.assertFalse((ROOT / "models" / "tesseract" / "heb.traineddata").exists())

    def test_integrity_report_script_exists_and_compiles(self):
        path = ROOT / "בדיקת_תקינות_מודלים.py"
        self.assertTrue(path.is_file())
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
        self.assertTrue((ROOT / "בדיקת_תקינות_מודלים.bat").is_file())


if __name__ == "__main__":
    unittest.main()
