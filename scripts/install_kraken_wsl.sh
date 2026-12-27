#!/usr/bin/env bash
set -euo pipefail
LAB_ROOT="${1:-}"
if [[ -z "$LAB_ROOT" || ! -d "$LAB_ROOT" ]]; then
  echo "Usage: $0 /mnt/c/path/to/Kitav_Lab_0_4" >&2; exit 2
fi
LAB_ROOT="$(cd "$LAB_ROOT" && pwd)"
mkdir -p "$HOME/.venvs" "$HOME/src"
if ! command -v git >/dev/null 2>&1; then
  echo "git is missing. Run: sudo apt update && sudo apt install -y git python3-venv python3-pip" >&2
  exit 3
fi

PY=""
for candidate in python3.12 python3.11 python3.13; do
  if command -v "$candidate" >/dev/null 2>&1; then PY="$(command -v "$candidate")"; break; fi
done
if [[ -z "$PY" ]]; then
  echo "Python 3.11, 3.12 או 3.13 לא נמצא ב-WSL." >&2
  echo "ב-Ubuntu 24.04 אפשר להתקין: sudo apt update && sudo apt install -y python3-venv python3-pip git" >&2
  exit 3
fi
"$PY" - <<'PY'
import sys
assert sys.version_info >= (3, 11) and sys.version_info < (3, 14), sys.version
print('Selected WSL Python:', sys.version.split()[0])
PY

VENV="$HOME/.venvs/kitav-r4d"
if [[ ! -x "$VENV/bin/python" ]]; then "$PY" -m venv "$VENV"; fi
source "$VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install --prefer-binary 'Pillow>=10,<12' 'kraken==7.0.2'

REPO="$HOME/src/heocr-engine"
if [[ ! -d "$REPO/.git" ]]; then
  git clone --depth 1 https://github.com/HeOCR/heocr-engine "$REPO"
else
  git -C "$REPO" pull --ff-only
fi
# Install without dependency resolution so pip cannot silently replace pinned Kraken 7.0.2.
python -m pip install --no-deps -e "$REPO"

KR_VERSION="$(python -c 'import importlib.metadata; print(importlib.metadata.version("kraken"))')"
ENG_VERSION="$(python -c 'import importlib.metadata; print(importlib.metadata.version("heocr-engine"))')"
if [[ "$KR_VERSION" != "7.0.2" ]]; then echo "Kraken version mismatch: $KR_VERSION" >&2; exit 4; fi
heocr-engine --help >/dev/null
python - "$LAB_ROOT" "$VENV" "$REPO" "$KR_VERSION" "$ENG_VERSION" <<'PY'
import json, pathlib, subprocess, sys, datetime
root=pathlib.Path(sys.argv[1])
repo=pathlib.Path(sys.argv[3])
commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
record={
  'status':'ready','platform':'WSL2/Linux','venv':sys.argv[2],
  'heocr_engine_repo':str(repo),'heocr_engine_commit':commit,
  'kraken_version':sys.argv[4],'heocr_engine_version':sys.argv[5],
  'updated':datetime.datetime.now(datetime.timezone.utc).isoformat()
}
(root/'kraken_wsl_status.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(record,ensure_ascii=False,indent=2))
PY

echo "Kraken 7.0.2 + heocr-engine installed in $VENV"
echo "Note: R4d/A1/R3h weights are unpublished/private; no model download step is available."
echo "You may use public Kraken baselines only after obtaining their model files from the official public source."
