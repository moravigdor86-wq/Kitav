from pathlib import Path
import unittest
import re

ROOT = Path(__file__).resolve().parent

class InstallScriptTests(unittest.TestCase):
    def test_native_windows_installer_does_not_install_kraken(self):
        script=(ROOT/'scripts'/'install_engines.ps1').read_text(encoding='utf-8-sig')
        self.assertIn('heocr-0.4.23-py3-none-any.whl',script)
        self.assertIn('WSL2',script)
        self.assertNotIn('pip install --prefer-binary --timeout 120 --retries 4 -r requirements-r4d-lab.txt',script)
        self.assertNotIn("'.venv-r4d\\Scripts\\python.exe'",script)

    def test_heocr_installer_pins_wheel_and_prepares_offline_models(self):
        script=(ROOT/'scripts'/'install_engines.ps1').read_text(encoding='utf-8-sig')
        self.assertIn('heocr-0.4.23-py3-none-any.whl',script)
        self.assertIn('8b904cd830576dd9b13540e0e820bd587fd2f42fc509483148a43578a02928ed',script)
        self.assertIn('opencv-python-headless>=4.10,<5',script)
        self.assertIn('HEOCR_MODELS',script)
        self.assertIn('heocr-seg-handwriting-onnx-v1.onnx',script)
        self.assertIn('da590ab68fa879aef0c360c2f1427fe94dd7d10379d99123b235c0da037ce1bd',script)
        self.assertIn('--min-bytes 5078708',script)
        self.assertIn('download_heocr.py',script)
        self.assertNotIn('--download-model',script)
        self.assertIn('heocr_environment_check.py',script)
        self.assertIn('verify_heocr_runtime.py',script)
        self.assertIn('bundled handwriting inference smoke test',script)
        self.assertIn('$RuntimeExit = $LASTEXITCODE',script)
        self.assertIn('if ($RuntimeExit -ne 0)',script)
        self.assertIn('Tesseract',script)
        # Do not redirect Tesseract to Kitav's Hebrew-only data folder.
        self.assertNotRegex(script, r'(?im)^\s*\$env:TESSDATA_PREFIX\s*=')
        lab_source=(ROOT/'lab.py').read_text(encoding='utf-8')
        self.assertNotIn("os.environ['TESSDATA_PREFIX'] = str(tessdata_dir)", lab_source)
        self.assertNotIn('R4d', script)

    def test_lab_and_installer_pin_the_same_heocr_wheel(self):
        installer=(ROOT/'scripts'/'install_engines.ps1').read_text(encoding='utf-8-sig')
        lab=(ROOT/'lab.py').read_text(encoding='utf-8')
        installer_hash=re.search(r"--sha256\s+'([0-9a-f]{64})'",installer)
        lab_hash=re.search(r"HEOCR_WHEEL_SHA256\s*=\s*'([0-9a-f]{64})'",lab)
        self.assertIsNotNone(installer_hash)
        self.assertIsNotNone(lab_hash)
        self.assertEqual(installer_hash.group(1),lab_hash.group(1))

    def test_worker_uses_hebrew_handwriting_options_explicitly(self):
        worker=(ROOT/'engines'/'heocr_worker.py').read_text(encoding='utf-8')
        self.assertIn('handwriting_auto_line', worker)
        self.assertIn('handwriting_auto_page', worker)
        self.assertIn('HEOCR_MODELS', worker)
        self.assertIn('HEOCR_TESSERACT', worker)
        self.assertNotIn('os.environ["TESSDATA_PREFIX"] = str(local_tessdata)', worker)

    def test_heocr_probe_exists_and_compiles(self):
        path=ROOT/'engines'/'heocr_environment_check.py'
        source=path.read_text(encoding='utf-8')
        compile(source, str(path), 'exec')
        self.assertIn('HANDWRITING_READER', source)
        self.assertIn('HANDWRITING_SEGMENTER_ONNX', source)
        self.assertIn('locate', source)

    def test_windows_evaluation_launchers_call_local_tools(self):
        compare=(ROOT/'השוואת_תוצאות.bat').read_text(encoding='utf-8')
        self.assertIn('.venv-lab\\Scripts\\python.exe', compare)
        self.assertIn('kitav_engine.evaluation.compare', compare)
        self.assertIn('evaluation.json', compare)
        self.assertIn('evaluation.html', compare)
        self.assertIn('set "REFERENCE=%~1"', compare)
        self.assertIn('set "PREDICTION=%~2"', compare)
        self.assertIn('without surrounding quotation marks', compare)

        aggregate=(ROOT/'איחוד_תוצאות.bat').read_text(encoding='utf-8')
        self.assertIn('kitav_engine.evaluation.aggregate', aggregate)
        self.assertIn('results\\aggregate.json', aggregate)
        self.assertIn('results\\aggregate.html', aggregate)
        self.assertIn('set "REPORTS=%*"', aggregate)
        self.assertIn('quotation marks around every path', aggregate)

    def test_heocr_installer_uses_dedicated_python_313_64_bit(self):
        script=(ROOT/'scripts'/'install_engines.ps1').read_text(encoding='utf-8-sig')
        self.assertIn('function Find-HeOCRPython313', script)
        self.assertIn("Prefix=@('-3.13')", script)
        self.assertIn("$HeocrPythonVersion -ne '3.13'", script)
        self.assertIn("$HeocrPythonBits -ne '64'", script)
        self.assertNotIn("& $BasePy -m venv (Join-Path $Root '.venv-heocr')", script)

    def test_heocr_dependency_pins_are_consistent(self):
        requirements=(ROOT/'kitav_engine'/'requirements-heocr.txt').read_text(encoding='utf-8')
        self.assertIn('heocr==0.4.23', requirements)
        self.assertNotIn('heocr==0.4.22', requirements)
        workflow=(ROOT/'.github'/'workflows'/'ci.yml').read_text(encoding='utf-8')
        self.assertIn('HeOCR 0.4.23 runtime (Python 3.13', workflow)
        self.assertIn('python-version: "3.13"', workflow)

    def test_stage1_heocr_launcher_runs_full_page_and_all_lines(self):
        script=(ROOT/'scripts'/'run_heocr_stage1.ps1').read_text(encoding='utf-8-sig')
        self.assertIn(".venv-heocr\\Scripts\\python.exe",script)
        self.assertIn("heocr_worker.py",script)
        self.assertIn("'--max-lines', '0'",script)
        self.assertIn("stage1_summary.json",script)
        self.assertIn("whole_page.txt",script)
        self.assertIn("line_text.txt",script)
        self.assertIn("No human-verified transcription",script)
        self.assertNotIn("r4d_worker.py",script)
        launcher=(ROOT/'בדיקת_HeOCR_שלב_1.bat').read_text(encoding='utf-8')
        self.assertIn('scripts\\run_heocr_stage1.ps1',launcher)

    def test_stage1_rejects_known_overlay_image_and_records_source_hash(self):
        script=(ROOT/'scripts'/'run_heocr_stage1.ps1').read_text(encoding='utf-8-sig')
        self.assertIn('c49835ad4ba381237b12f8169dcef66ba4bcd8331e1411cb9081ba93ee62569c', script)
        self.assertIn('Get-FileHash -LiteralPath $ImagePath -Algorithm SHA256', script)
        self.assertIn('source_sha256 = $Result.source_sha256', script)
        self.assertIn('תמונת המקור הנקייה', script)

    def test_stage1_requires_python_313_64_bit_and_separates_blank_reads(self):
        script=(ROOT/'scripts'/'run_heocr_stage1.ps1').read_text(encoding='utf-8-sig')
        self.assertIn("$PythonVersion -ne '3.13'", script)
        self.assertIn("$PythonBits -ne '64'", script)
        self.assertIn("python_version = $PythonVersion", script)
        self.assertIn("python_bits = $PythonBits", script)
        self.assertIn("failed_or_skipped_line_reads", script)
        self.assertIn("successful_nonblank_line_reads", script)
        self.assertNotIn("failed_or_blank_line_reads", script)

    def test_stage1_summary_records_timings_and_confidence_metadata(self):
        script=(ROOT/'scripts'/'run_heocr_stage1.ps1').read_text(encoding='utf-8-sig')
        for field in (
            'total_runtime_seconds',
            'whole_page_runtime_seconds',
            'segmentation_runtime_seconds',
            'line_ocr_total_runtime_seconds',
            'line_ocr_average_runtime_seconds',
            'blank_line_reads',
            'confidence_metadata_items',
            'confidence_note',
        ):
            self.assertIn(field, script)

    def test_wsl_installer_pins_kraken_and_engine(self):
        script=(ROOT/'scripts'/'install_kraken_wsl.sh').read_text(encoding='utf-8')
        self.assertIn("kraken==7.0.2",script)
        self.assertIn('pip install --no-deps -e',script)

    def test_model_downloader_verifies_hashes(self):
        script=(ROOT/'scripts'/'download_r4d_models_wsl.sh').read_text(encoding='utf-8')
        self.assertIn('private storage',script)
        self.assertIn('archival references',script)
        self.assertIn('will not run kraken get',script)
        self.assertIsNone(re.search(r'^\s*kraken\s+get\s+', script, re.MULTILINE))
        ps1=(ROOT/'scripts'/'download_r4d_models_wsl.ps1').read_text(encoding='utf-8-sig')
        self.assertIn('אינם זמינים להורדה ציבורית',ps1)
        self.assertIn('אינו מנסה להריץ kraken get',ps1)
        self.assertIsNone(re.search(r'^\s*kraken\s+get\s+', ps1, re.MULTILINE))

    def test_public_kraken_73_installer_isolated_from_legacy_r4d(self):
        installer=(ROOT/'scripts'/'install_kraken_7_3_wsl.sh').read_text(encoding='utf-8')
        verifier=(ROOT/'scripts'/'verify_kraken_7_3.py').read_text(encoding='utf-8')
        wrapper=(ROOT/'scripts'/'install_kraken_7_3_wsl.ps1').read_text(encoding='utf-8-sig')
        self.assertIn('"kraken==7.3"', installer)
        self.assertIn('kitav-kraken-7_3', installer)
        self.assertIn('10.5281/zenodo.21788410', installer)
        self.assertIn('verify_kraken_7_3.py', installer)
        self.assertIn('KRAKEN_VERSION = "7.3"', verifier)
        self.assertIn('f3d933d00dba8b47bbc2f11804cd32f0', verifier)
        self.assertIn('e3411a453ce3b9e9efae3f8631d85762', verifier)
        self.assertIn('accuracy_claim', verifier)
        self.assertIn('install_kraken_7_3_wsl.sh', wrapper)
        # Preserve the legacy R4D/HeOCR compatibility environment on Kraken 7.0.2.
        legacy=(ROOT/'scripts'/'install_kraken_wsl.sh').read_text(encoding='utf-8')
        self.assertIn('kraken==7.0.2', legacy)
        manifest=(ROOT/'kitav_engine'/'archival_models.json').read_text(encoding='utf-8')
        self.assertIn('"kraken_version": "7.0.2"', manifest)

if __name__ == '__main__':
    unittest.main()
