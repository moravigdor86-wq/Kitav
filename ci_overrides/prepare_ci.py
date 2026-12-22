"""Apply small cross-platform adjustments to the unpacked CI test suite."""
from __future__ import annotations

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old in text:
        path.write_text(text.replace(old, new), encoding="utf-8")


def main() -> int:
    # Git for Windows may not materialize all non-ASCII source paths uniformly.
    # Public ASCII aliases are committed at the repository root.
    lab_test = ROOT / "test_lab_package.py"
    model_test = ROOT / "test_model_integrity.py"
    replace_once(lab_test, '"README_מעבדה.txt"', '"README_LAB.md"')
    replace_once(lab_test, '"בדיקת_תקינות_מודלים.py"', '"model_integrity.py"')
    replace_once(model_test, '"בדיקת_תקינות_מודלים.py"', '"model_integrity.py"')
    replace_once(model_test, '"בדיקת_תקינות_מודלים.bat"', '"check_models.bat"')

    # Kraken/heocr-engine is intentionally WSL2/Linux-only. The public CI
    # exercises its integration contract on Ubuntu; Windows validates metadata
    # and the explicit platform guard instead of pretending to run Kraken natively.
    pipeline_test = ROOT / "test_r4d_pipeline.py"
    text = pipeline_test.read_text(encoding="utf-8")
    if "import sys" not in text:
        text = text.replace("import tempfile\n", "import tempfile\nimport sys\n", 1)
    target = "    def test_pipeline_uses_python_api_and_region_order_with_mock_cli(self):"
    decorator = '    @unittest.skipIf(sys.platform == "win32", "Kraken pipeline is WSL2/Linux-only")\n'
    if target in text and decorator.strip() not in text:
        text = text.replace(target, decorator + target, 1)
    pipeline_test.write_text(text, encoding="utf-8")

    missing = [name for name in ("README_LAB.md", "model_integrity.py", "check_models.bat") if not (ROOT / name).is_file()]
    if missing:
        raise SystemExit(f"Required ASCII CI support files missing: {missing}")
    print("CI compatibility preparation completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
