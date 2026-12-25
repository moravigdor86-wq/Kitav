#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || ! -d "$1" ]]; then
  echo "Usage: $0 /mnt/c/path/to/Kitav" >&2
  exit 2
fi
LAB_ROOT="$(cd "$1" && pwd)"
PY=""
for candidate in python3.12 python3.13 python3.11 python3.14; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PY="$(command -v "$candidate")"
    break
  fi
done
if [[ -z "$PY" ]]; then
  echo "Python 3.12, 3.13, 3.11 או 3.14 לא נמצא ב-WSL." >&2
  echo "ב-Ubuntu 24.04 אפשר להשתמש ב-Python 3.12 שמותקן כברירת מחדל." >&2
  exit 3
fi
"$PY" - <<'PY'
import sys
assert (3, 10) <= sys.version_info[:2] < (3, 15), sys.version
print("Selected Python:", sys.version.split()[0])
PY
VENV="$HOME/.venvs/kitav-kraken-7_3"
mkdir -p "$HOME/.venvs"
if [[ ! -x "$VENV/bin/python" ]]; then "$PY" -m venv "$VENV"; fi
source "$VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install --prefer-binary "kraken==7.3"
# Use the version-specific DOI so the model identity is stable.
kraken get "10.5281/zenodo.21788410"
OUT="$LAB_ROOT/results/kraken_7_3_smoke"
python "$LAB_ROOT/scripts/verify_kraken_7_3.py" --output-dir "$OUT"
python - "$LAB_ROOT" "$VENV" "$OUT" <<'PY'
import json, pathlib, subprocess, sys, datetime
root=pathlib.Path(sys.argv[1])
venv=pathlib.Path(sys.argv[2])
out=pathlib.Path(sys.argv[3])
report=json.loads((out/"kraken_7_3_smoke.json").read_text(encoding="utf-8"))
record={
  "status":"ready" if report.get("status")=="success" else "failed",
  "runtime":"Kraken 7.3", "platform":"WSL2/Linux", "venv":str(venv),
  "python":subprocess.check_output([str(venv/"bin/python"),"-c","import sys; print(sys.version.split()[0])"],text=True).strip(),
  "blla_md5":report["blla"]["md5"],
  "ppocrv6_medium_md5":report["recognizer"]["md5"],
  "smoke_report":str(out/"kraken_7_3_smoke.json"),
  "accuracy_claim":False,
  "updated":datetime.datetime.now(datetime.timezone.utc).isoformat()
}
(root/"kraken_7_3_status.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(record,ensure_ascii=False,indent=2))
PY
echo "Kraken 7.3 + BLLA v2 + PP-OCRv6 medium smoke test completed."
echo "This is synthetic inference only; it does not establish real Hebrew accuracy."
