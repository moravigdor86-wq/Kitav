#!/usr/bin/env bash
set -euo pipefail
IMAGE="${1:-}"; OUT="${2:-}"; MODEL_DIR="${3:-}"; MANIFEST="${4:-}"
if [[ -z "$IMAGE" || -z "$OUT" || -z "$MODEL_DIR" || -z "$MANIFEST" ]]; then
  echo "Usage: $0 IMAGE OUTPUT_DIR MODEL_DIR ARCHIVAL_MODELS_JSON" >&2; exit 2
fi
VENV="$HOME/.venvs/kitav-r4d"
if [[ ! -x "$VENV/bin/python" ]]; then echo "Kraken environment missing; run install_kraken_wsl.sh first." >&2; exit 3; fi
source "$VENV/bin/activate"
mkdir -p "$OUT"
PRED="$OUT/prediction.json"; GEOM="$OUT/geometry.json"
rm -f "$PRED" "$GEOM"

# Verify every locally supplied, authorized model before running inference.
# The model weights are unpublished/private; this script never downloads them.
python - "$MODEL_DIR" "$MANIFEST" <<'PY'
import hashlib, json, pathlib, sys
root=pathlib.Path(sys.argv[1]); manifest=json.loads(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
for model in manifest['models']:
    p=root/model['filename']
    if not p.is_file(): raise SystemExit(f'Missing model: {p.name}')
    if p.stat().st_size != model['size_bytes']: raise SystemExit(f'Size mismatch: {p.name}')
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    if h.lower() != model['sha256'].lower(): raise SystemExit(f'SHA-256 mismatch: {p.name}')
    print(f'VERIFIED {p.name} {h}')
PY

heocr-engine kraken "$IMAGE" "$PRED" \
  --api python \
  --segmentation-model "$MODEL_DIR/heocr-r4d-segmentation.safetensors" \
  --reading-order-model "$MODEL_DIR/heocr-a1-reading-order.safetensors" \
  --reading-order-classes region \
  --recognition-model "$MODEL_DIR/heocr-r3h-recognition.safetensors" \
  --geometry-output "$GEOM" \
  --device cpu

if [[ ! -s "$GEOM" ]]; then echo "heocr-engine did not produce geometry.json" >&2; exit 5; fi
python - "$PRED" "$GEOM" "$OUT/worker_result.json" <<'PY'
import json, pathlib, sys, importlib.metadata
pred_path, geom_path, out_path=map(pathlib.Path,sys.argv[1:])
geometry=json.loads(geom_path.read_text(encoding='utf-8'))
prediction=json.loads(pred_path.read_text(encoding='utf-8')) if pred_path.exists() else None
lines=geometry.get('lines',[]) if isinstance(geometry,dict) else []
record={
 'status':'success','engine':'HeOCR R4d + A1 + R3h',
 'kraken_version':importlib.metadata.version('kraken'),
 'heocr_engine_version':importlib.metadata.version('heocr-engine'),
 'line_count':len(lines),'line_order':geometry.get('line_order'),
 'geometry_file':str(geom_path),'prediction_file':str(pred_path),
 'geometry':geometry,'prediction':prediction,
 'recognition_scope_warning':('R3h was trained on synthetic font-rendered Hebrew pages; its text is diagnostic only '
    'and is not validated for real human cursive handwriting. Compare the HeOCR 0.4.22 bundled handwriting '
    'line reader separately on one-line crops.'),
}
out_path.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':'success','line_count':len(lines)},ensure_ascii=False))
PY
