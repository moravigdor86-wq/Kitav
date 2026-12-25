"""Prepare cross-platform test expectations after the source archive is unpacked."""
from __future__ import annotations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old in text:
        path.write_text(text.replace(old, new), encoding="utf-8")


def main() -> int:
    # Windows runners may not materialize Hebrew filenames consistently.
    replace_once(ROOT / "test_lab_package.py", '"README_מעבדה.txt"', '"README_LAB.md"')
    replace_once(ROOT / "test_lab_package.py", '"בדיקת_תקינות_מודלים.py"', '"model_integrity.py"')
    replace_once(ROOT / "test_model_integrity.py", '"בדיקת_תקינות_מודלים.py"', '"model_integrity.py"')
    replace_once(ROOT / "test_model_integrity.py", '"בדיקת_תקינות_מודלים.bat"', '"check_models.bat"')

    # Kraken/heocr-engine is WSL2/Linux-only. Test this integration contract on Ubuntu.
    pipeline = ROOT / "test_r4d_pipeline.py"
    text = pipeline.read_text(encoding="utf-8")
    if "import sys" not in text:
        text = text.replace("import tempfile\n", "import tempfile\nimport sys\n", 1)
    target = "    def test_pipeline_uses_python_api_and_region_order_with_mock_cli(self):"
    decorator = '    @unittest.skipIf(sys.platform == "win32", "Kraken pipeline is WSL2/Linux-only")\n'
    if target in text and decorator.strip() not in text:
        text = text.replace(target, decorator + target, 1)
    pipeline.write_text(text, encoding="utf-8")

    required = ("README_LAB.md", "model_integrity.py", "check_models.bat")
    missing = [name for name in required if not (ROOT / name).is_file()]
    if missing:
        raise SystemExit(f"Missing ASCII CI support files: {missing}")
    print("CI compatibility preparation completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
