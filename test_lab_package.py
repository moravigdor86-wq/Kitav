from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


def test_public_package_contains_expected_sources_and_no_private_samples():
    required = [
        "VERSION.txt", "lab.py", "engines/heocr_worker.py", "engines/heocr_environment_check.py",
        "engines/kraken_73_worker.py", "scripts/run_kraken_7_3_wsl.ps1", "test_kraken_73_worker.py",
        "engines/r4d_worker.py", "requirements-lab.txt", "requirements-heocr-lab.txt",
        "requirements-r4d-lab.txt", "README_מעבדה.txt", "kitav_engine/archival_models.json",
        "kitav_engine/public_kraken_baselines.json", "בדיקת_תקינות_מודלים.py",
        "scripts/install_kraken_wsl.sh", "scripts/download_r4d_models_wsl.sh",
        "scripts/run_r4d_pipeline_wsl.sh", "test_hybrid_engine.py", "test_heocr_worker.py",
        "test_heocr_environment_check.py", "test_tesseract_resilience.py",
        "test_r4d_pipeline.py", "test_install_scripts.py", "test_lab_tesseract_line_selection.py",
        "kitav_engine/evaluation/__init__.py", "kitav_engine/evaluation/metrics.py",
        "kitav_engine/evaluation/compare.py", "kitav_engine/evaluation/aggregate.py",
        "kitav_engine/evaluation/annotate.html", "kitav_engine/evaluation/run_hebrew_handwriting_benchmark.py",
        "docs/HEBREW_HANDWRITING_DATASETS.md", "open_reference_annotator.bat",
        "בדיקת_כתב_יד_עברי.bat", "השוואת_תוצאות.bat", "איחוד_תוצאות.bat",
        "test_evaluation_metrics.py", "test_evaluation_aggregate.py", "test_annotation_tool.py",
        "test_hebrew_handwriting_benchmark.py",
        "kitav_engine/segmentation_lab/hybrid.py", "kitav_engine/segmentation_lab/geometry_refine.py",
        ".github/workflows/ci.yml",
    ]
    for relative in required:
        assert (ROOT / relative).is_file(), relative

    # Private user documents and generated OCR outputs must never enter the public repo.
    assert not (ROOT / "samples").exists()
    assert not (ROOT / "results").exists()
    assert not (ROOT / "lab_workspace").exists()
    # Runtime model cache directories may be created empty; no model binaries are committed.
    model_files = [p for p in (ROOT / "models").rglob("*") if p.is_file()] if (ROOT / "models").exists() else []
    assert not model_files
    forbidden_suffixes = {".onnx", ".traineddata", ".mlmodel", ".safetensors", ".pt", ".pth"}
    assert not [p for p in ROOT.rglob("*") if p.is_file() and p.suffix.lower() in forbidden_suffixes]


def test_hebrew_benchmark_runner_documents_access_and_keeps_reports_transcript_free():
    runner = (ROOT / "kitav_engine" / "evaluation" / "run_hebrew_handwriting_benchmark.py").read_text(encoding="utf-8")
    documentation = (ROOT / "docs" / "HEBREW_HANDWRITING_DATASETS.md").read_text(encoding="utf-8")
    assert "ivrit-ai/hebrew-handwriting-ocr-benchmark" in runner
    assert "metrics_including_blank_and_failed_reads" in runner
    assert "metrics_excluding_blank_and_failed_reads" in runner
    assert "word_coverage" in runner
    assert "No page images, reference text, OCR text" in runner
    assert "Do not train or tune on this held-out test set." in documentation
    assert "heocr-reader-handwriting-full v1.3" in documentation
    assert "206 of these 225" in documentation
    assert "per scan" in documentation or "per-scan" in documentation


def test_windows_hebrew_benchmark_launcher_uses_local_heocr_and_opens_html():
    launcher = (ROOT / "בדיקת_כתב_יד_עברי.bat").read_text(encoding="utf-8-sig")
    assert ".venv-heocr\\Scripts\\python.exe" in launcher
    assert "kitav_engine.evaluation.run_hebrew_handwriting_benchmark" in launcher
    assert "--open-report" in launcher
    assert "start" not in launcher
    assert "results\\hebrew_handwriting_benchmark\\report.html" not in launcher


def test_archival_model_manifest_is_explicit_about_private_availability():
    manifest = json.loads((ROOT / "kitav_engine" / "archival_models.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "kitav_lab.archival_models.v1"
    assert {item["id"] for item in manifest["models"]} == {"r4d", "a1", "r3h"}
    assert all(item["publication_status"] == "unpublished" for item in manifest["models"])
    assert all(item["weight_access"] == "private_storage" for item in manifest["models"])


def test_public_kraken_manifest_has_licence_and_hash_metadata():
    manifest = json.loads((ROOT / "kitav_engine" / "public_kraken_baselines.json").read_text(encoding="utf-8"))
    assert {item["id"] for item in manifest["models"]} == {"blla", "biblia_01"}
    for item in manifest["models"]:
        assert item["license"]
        assert len(item["sha256"]) == 64


def test_heocr_runtime_pin_and_windows_installer_use_verified_0423():
    requirements = (ROOT / "requirements-heocr-lab.txt").read_text(encoding="utf-8")
    installer = (ROOT / "scripts" / "install_engines.ps1").read_text(encoding="utf-8-sig")
    runner = (ROOT / "lab.py").read_text(encoding="utf-8")

    assert "heocr==0.4.23" in requirements
    assert "heocr-0.4.23-py3-none-any.whl" in installer
    assert "8b904cd830576dd9b13540e0e820bd587fd2f42fc509483148a43578a02928ed" in installer
    assert "0.4.22" not in installer
    assert "0.4.23" in runner
    assert (ROOT / "engines" / "verify_heocr_runtime.py").is_file()
    verifier = (ROOT / "engines" / "verify_heocr_runtime.py").read_text(encoding="utf-8")
    assert "HandwritingLineReader(" in verifier
    assert "line_reader.read(synthetic_line)" in verifier
    assert "synthetic_line_inference" in verifier
    assert "alphabet_sha256=ALPHABET_SHA256" in verifier
    assert "priors_sha256=PRIORS_SHA256" in verifier


def test_windows_lab_installer_accepts_python_314_first():
    installer = (ROOT / "scripts" / "install_lab.ps1").read_text(encoding="utf-8-sig")
    assert "foreach ($v in @('3.14','3.13','3.12','3.11'))" in installer
    assert "$v[0] -in @('3.14','3.13','3.12','3.11')" in installer
    assert "בגרסה 3.11–3.14" in installer


def test_windows_full_run_launcher_supports_drag_drop_and_opens_latest_report():
    launcher = (ROOT / "הרץ_בדיקה_מלאה.bat").read_text(encoding="utf-8-sig")
    assert 'set "IMAGE_PATH=%~1"' in launcher
    assert "lab.py run --image" in launcher
    assert 'results\\latest.txt' in launcher
    assert 'start "" "%~dp0%REPORT_PATH%"' in launcher
    assert 'exit /b %RUN_EXIT%' in launcher
