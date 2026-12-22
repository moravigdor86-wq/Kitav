# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, platform, re, shutil, subprocess, sys, time, traceback
from datetime import datetime
from pathlib import Path
from typing import Any
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parent
ENGINE_ROOT = ROOT / 'kitav_engine'
WORKSPACE = ROOT / 'lab_workspace'
RESULTS = ROOT / 'results'
LOGS = ROOT / 'logs'
MODEL_DIR_R4D = ROOT / 'models' / 'r4d'
MODEL_MANIFEST = ENGINE_ROOT / 'archival_models.json'
HEOCR_WHEEL_SHA256 = '781af977e1c5015eb5e02061becacfc8e2db95867e55e30b817e4e4e4e6385a6'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def detect_tesseract() -> dict[str, Any]:
    candidates = []
    if os.environ.get('TESSERACT_CMD'):
        candidates.append(os.environ['TESSERACT_CMD'])
    found = shutil.which('tesseract')
    if found: candidates.append(found)
    local = ROOT / 'tools' / 'Tesseract-OCR' / ('tesseract.exe' if os.name == 'nt' else 'tesseract')
    if local.is_file(): candidates.append(str(local))
    if os.name == 'nt':
        try:
            for sibling in ROOT.parent.iterdir():
                candidate = sibling / 'tools' / 'Tesseract-OCR' / 'tesseract.exe'
                if candidate.is_file(): candidates.append(str(candidate))
        except Exception: pass
        for base in [os.environ.get('ProgramFiles'), os.environ.get('ProgramFiles(x86)'), os.environ.get('LOCALAPPDATA')]:
            if base:
                for suffix in [r'Tesseract-OCR\tesseract.exe', r'Programs\Tesseract-OCR\tesseract.exe']:
                    candidate = Path(base) / suffix
                    if candidate.is_file(): candidates.append(str(candidate))
    seen = set()
    for candidate in candidates:
        if candidate in seen: continue
        seen.add(candidate)
        try:
            v = subprocess.run([candidate, '--version'], capture_output=True, text=True, timeout=15)
            langs = subprocess.run([candidate, '--list-langs'], capture_output=True, text=True, timeout=20)
            combined = (langs.stdout or '') + '\n' + (langs.stderr or '')
            # Debian may display Hebrew as a language name; Windows Tesseract usually uses the code "heb".
            hebrew = bool(re.search(r'(?im)^\s*(heb|hebrew)\s*
        except Exception as exc:
            continue
    return {'available': False, 'path': None, 'version': None, 'hebrew_data': False,
            'note': 'Tesseract לא נמצא ב-PATH. אפשר להגדיר TESSERACT_CMD.'}


def _venv_python(kind: str) -> Path:
    if os.name == 'nt':
        return ROOT / f'.venv-{kind}' / 'Scripts' / 'python.exe'
    return ROOT / f'.venv-{kind}' / 'bin' / 'python'


def _model_inventory() -> dict[str, Any]:
    try:
        manifest = json.loads(MODEL_MANIFEST.read_text(encoding='utf-8'))
    except Exception as exc:
        return {'manifest_error': f'{type(exc).__name__}: {exc}'}
    status = {}
    for item in manifest.get('models', []):
        path = MODEL_DIR_R4D / item['filename']
        exists = path.is_file()
        verified = False
        actual_sha = None
        if exists:
            try:
                actual_sha = sha256(path)
                verified = path.stat().st_size == item['size_bytes'] and actual_sha == item['sha256']
            except Exception:
                pass
        status[item['id']] = {'exists': exists, 'verified': verified,
                              'publication_status': item.get('publication_status', 'unknown'),
                              'weight_access': item.get('weight_access', 'unknown'),
                              'downloadable_from_archival_doi': item.get('downloadable_from_archival_doi', False),
                              'path': str(path), 'expected_sha256': item.get('sha256'),
                              'actual_sha256': actual_sha}
    return status


def env_inventory() -> dict[str, Any]:
    modules = {}
    for name in ['PIL','numpy','cv2','pytesseract','onnxruntime','torch','kraken','heocr','heocr_engine']:
        try: modules[name] = bool(importlib.util.find_spec(name))
        except Exception: modules[name] = False
    interpreters = {}
    for key in ['lab', 'heocr', 'r4d']:
        p = _venv_python(key) if key != 'lab' else (ROOT / '.venv-lab' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python'))
        if key == 'r4d' and os.name != 'nt' and not p.is_file():
            wsl_home_env = Path.home() / '.venvs' / 'kitav-r4d' / 'bin' / 'python'
            if wsl_home_env.is_file():
                p = wsl_home_env
        interpreters[key] = {'path': str(p), 'exists': p.is_file()}
    heocr_env = interpreters['heocr']
    if heocr_env['exists']:
        try:
            exe = Path(heocr_env['path'])
            check = subprocess.run([str(exe), '-c', 'import importlib.metadata; print(importlib.metadata.version("heocr"))'],
                                   capture_output=True, text=True, timeout=20)
            heocr_env['version'] = check.stdout.strip() if check.returncode == 0 else None
        except Exception as exc:
            heocr_env['version_error'] = f'{type(exc).__name__}: {exc}'
    if heocr_env.get('exists'):
        try:
            probe_script = ROOT / 'engines' / 'heocr_environment_check.py'
            probe_env = os.environ.copy()
            probe_env['HEOCR_MODELS'] = str(ROOT / 'models' / 'heocr-cache')
            probe_env['HEOCR_NO_UPDATE_CHECK'] = '1'
            probe_env['HF_HUB_OFFLINE'] = '1'
            probe_args = [heocr_env['path'], str(probe_script), '--root', str(ROOT), '--output',
                          str(ROOT / 'results' / 'heocr_environment_check.json')]
            tess_path = detect_tesseract().get('path')
            if tess_path:
                probe_args += ['--tesseract', str(tess_path)]
            probe = subprocess.run(probe_args, capture_output=True, text=True, encoding='utf-8',
                                   errors='replace', timeout=90, env=probe_env)
            if probe.stdout.strip():
                try:
                    interpreters['heocr']['probe'] = json.loads(probe.stdout)
                except json.JSONDecodeError:
                    interpreters['heocr']['probe_output'] = probe.stdout[-4000:]
            interpreters['heocr']['probe_return_code'] = probe.returncode
            if probe.stderr.strip():
                interpreters['heocr']['probe_stderr'] = probe.stderr[-2000:]
        except Exception as exc:
            interpreters['heocr']['probe_error'] = f'{type(exc).__name__}: {exc}'
    wsl_status_path = ROOT / 'kraken_wsl_status.json'
    try:
        wsl_status = json.loads(wsl_status_path.read_text(encoding='utf-8')) if wsl_status_path.is_file() else {'status': 'not_configured'}
    except Exception as exc:
        wsl_status = {'status': 'invalid_status_file', 'reason': str(exc)}
    return {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
            'modules': modules, 'tesseract': detect_tesseract(), 'separate_envs': interpreters,
            'heocr_environment': heocr_env, 'kraken_wsl': wsl_status,
            'models': _model_inventory(),
            'model_note': 'R4d/A1/R3h are unpublished/private according to official release status. Authorized local copies are still checked by size and SHA-256; R3h is not validated for human cursive handwriting.'}


def append_log(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(text.rstrip() + '\n')


def ensure_sample_dataset(image_path: Path) -> dict[str, Any]:
    """Register a user-supplied image in a local-only workspace without overwriting it.

    The public repository intentionally contains no personal document samples.
    A stable opaque ID is derived from the image bytes, not from its filename.
    """
    image_path = image_path.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    sys.path.insert(0, str(ENGINE_ROOT))
    from segmentation_lab.io import create_workspace, register_image, load_dataset

    digest = sha256(image_path)
    sample_id = f"page_{digest[:12]}"
    dataset_id = sample_id
    create_workspace(WORKSPACE)
    dataset_dir = WORKSPACE / 'datasets' / dataset_id
    if (dataset_dir / 'manifest.json').is_file():
        _, manifest = load_dataset(WORKSPACE, dataset_id)
        found = any(item.get('id') == sample_id for item in manifest.get('items', []))
        if not found:
            register_image(WORKSPACE, dataset_id, image_path, sample_id, 'unlabelled',
                           {'label': 'User-provided local document', 'privacy': 'local_only'})
    else:
        register_image(WORKSPACE, dataset_id, image_path, sample_id, 'unlabelled',
                       {'label': 'User-provided local document', 'privacy': 'local_only'})
    _, manifest = load_dataset(WORKSPACE, dataset_id)
    item = next(item for item in manifest['items'] if item.get('id') == sample_id)
    copied_image = (dataset_dir / item['image']).resolve()
    return {'dataset_id': dataset_id, 'sample_id': sample_id, 'manifest_item': item,
            'image': str(copied_image), 'sha256': digest}


def run_local_segmentation(sample: dict, stamp: str) -> dict[str, Any]:
    from segmentation_lab.runner import run_current_local
    run_id = f'{stamp}_kitav_local'
    result = run_current_local(WORKSPACE, ENGINE_ROOT, sample['dataset_id'], run_id, 'all')
    run_dir = Path(result['run_dir'])
    record = json.loads((run_dir / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()[0])
    preview = run_dir / record.get('preview', '')
    report_preview = RESULTS / stamp / 'kitav_local_overlay.png'
    if preview.is_file():
        report_preview.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(preview, report_preview)
    return {'status': 'success' if not record.get('error') else 'error', 'run_id': run_id,
            'line_count': len(record.get('predictions', [])), 'diagnostics': record.get('diagnostics', {}),
            'preview': str(report_preview) if report_preview.is_file() else None, 'error': record.get('error'),
            'predictions': record.get('predictions', [])}



def run_hybrid_segmentation(sample: dict, stamp: str) -> dict[str, Any]:
    from segmentation_lab.runner import run_hybrid_local
    run_id = f'{stamp}_hybrid'
    result = run_hybrid_local(WORKSPACE, ENGINE_ROOT, sample['dataset_id'], run_id, 'all')
    run_dir = Path(result['run_dir'])
    record = json.loads((run_dir / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()[0])
    preview = run_dir / record.get('preview', '')
    report_preview = RESULTS / stamp / 'hybrid_overlay.png'
    if preview.is_file():
        report_preview.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(preview, report_preview)
    # Build a visual contact sheet of all line crops, retaining reading order.
    crop_paths = [run_dir / item.get('crop', '') for item in record.get('predictions', [])]
    contact = RESULTS / stamp / 'hybrid_line_crops.png'
    if crop_paths:
        from PIL import ImageDraw
        thumbs = []
        for index, crop_path in enumerate(crop_paths, 1):
            if not crop_path.is_file():
                continue
            with Image.open(crop_path) as opened:
                crop = opened.convert('RGB')
                crop.thumbnail((680, 92))
            card = Image.new('RGB', (700, 118), 'white')
            draw = ImageDraw.Draw(card)
            draw.text((7, 4), f"H{index:02d}", fill=(170, 0, 0))
            card.paste(crop, (7, 22))
            thumbs.append(card)
        columns = 2
        rows = (len(thumbs) + columns - 1) // columns
        sheet = Image.new('RGB', (columns * 700, rows * 118), (235, 235, 235))
        for i, card in enumerate(thumbs):
            sheet.paste(card, ((i % columns) * 700, (i // columns) * 118))
        contact.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(contact, format='PNG', optimize=True)
    return {'status': 'success' if not record.get('error') else 'error',
            'run_id': run_id, 'line_count': len(record.get('predictions', [])),
            'diagnostics': record.get('diagnostics', {}),
            'preview': str(report_preview) if report_preview.is_file() else None,
            'contact_sheet': str(contact) if contact.is_file() else None,
            'error': record.get('error'), 'predictions': record.get('predictions', [])}



def select_segmentation(local: dict, hybrid: dict) -> dict[str, Any]:
    """Choose the preferred available segmentation without asking the user.

    The choice is based on internal structural agreement only. It is not an
    accuracy estimate and is intentionally conservative when the hybrid engine
    reports weak agreement or severe review flags.
    """
    local_ok = local.get('status') == 'success' and int(local.get('line_count') or 0) > 0
    hybrid_ok = hybrid.get('status') == 'success' and int(hybrid.get('line_count') or 0) > 0
    hdiag = hybrid.get('diagnostics') or {}
    hscore = float(hdiag.get('page_structural_score') or 0.0)
    hlines = int(hybrid.get('line_count') or 0)
    review_count = int(hdiag.get('review_line_count') or 0)
    review_ratio = review_count / max(1, hlines)
    local_lines = int(local.get('line_count') or 0)
    count_delta_ratio = abs(hlines - local_lines) / max(1, hlines, local_lines)
    local_predictions = local.get('predictions') if isinstance(local.get('predictions'), list) else []
    hybrid_predictions = hybrid.get('predictions') if isinstance(hybrid.get('predictions'), list) else []
    center_deltas = []
    if local_lines == hlines and local_lines and len(local_predictions) == len(hybrid_predictions):
        for old, new in zip(local_predictions, hybrid_predictions):
            old_box, new_box = old.get('bbox'), new.get('bbox')
            new_center = new.get('center_y')
            if isinstance(old_box, list) and len(old_box) == 4 and new_center is not None:
                old_center = (float(old_box[1]) + float(old_box[3])) / 2.0
                center_deltas.append(abs(old_center - float(new_center)))
    pitch = float(hdiag.get('estimated_pitch_px') or 28.0)
    center_tolerance = max(5.0, pitch * 0.36)
    center_agreement = (sum(1 for d in center_deltas if d <= center_tolerance) / len(center_deltas)
                        if center_deltas else None)
    mean_center_delta = (sum(center_deltas) / len(center_deltas)) if center_deltas else None
    max_center_delta = max(center_deltas) if center_deltas else None

    # Hybrid is preferred only when several independent image views agree,
    # its page structural score is adequate, line-level review flags are limited,
    # and it does not sharply diverge from the existing local segmenter.
    views = (hdiag.get('views') or {}).get('view_names') or []
    supporting = float(hdiag.get('mean_support_ratio') or 0.0)
    center_ok = center_agreement is None or center_agreement >= 0.70
    acceptable_hybrid = (hybrid_ok and hscore >= 72.0 and supporting >= 0.70
                         and review_ratio <= 0.30 and len(views) >= 3 and center_ok)
    if acceptable_hybrid:
        selected = 'hybrid_multiview'
        reason = 'החלוקה המשולבת נבחרה: קיימת הסכמה בין כמה תצוגות והמדדים המבניים עברו את ספי הבטיחות.'
    elif local_ok:
        selected = 'legacy_local_fallback'
        reason = 'החלוקה המשולבת לא עמדה בספי הבחירה; נבחר מנוע החלוקה המקומי הקודם כחלופת גיבוי.'
    elif hybrid_ok:
        selected = 'hybrid_multiview_low_confidence'
        reason = 'רק החלוקה המשולבת הייתה זמינה; התוצאה נשמרה אך סומנה לבדיקה בגלל ביטחון מבני נמוך.'
    else:
        selected = None
        reason = 'לא התקבלה חלוקת שורות תקינה מאף אחד מהמנועים הזמינים.'
    return {
        'selected_engine': selected, 'reason': reason,
        'hybrid_structural_score': round(hscore, 2),
        'hybrid_review_lines': review_count, 'hybrid_review_ratio': round(review_ratio, 4),
        'legacy_line_count': local_lines, 'hybrid_line_count': hlines,
        'line_count_delta_ratio': round(count_delta_ratio, 4),
        'hybrid_support_ratio': round(supporting, 4), 'views_used': views,
        'mean_center_delta_vs_legacy_px': round(mean_center_delta, 3) if mean_center_delta is not None else None,
        'max_center_delta_vs_legacy_px': round(max_center_delta, 3) if max_center_delta is not None else None,
        'center_agreement_ratio': round(center_agreement, 4) if center_agreement is not None else None,
        'center_agreement_tolerance_px': round(center_tolerance, 2),
        'warning': 'הבחירה מבוססת על הסכמה מבנית פנימית בלבד. ללא סימון אמת אנושי אין בכך הוכחת דיוק.',
    }


def run_tesseract(sample: dict, local_result: dict, stamp: str) -> dict[str, Any]:
    import pytesseract
    from pytesseract import Output
    from PIL import Image
    tess = detect_tesseract()
    if not tess.get('available') or not tess.get('hebrew_data'):
        return {'status': 'skipped', 'reason': 'Tesseract או נתוני עברית לא זמינים', 'tesseract': tess}
    pytesseract.pytesseract.tesseract_cmd = tess['path']
    # Keep the host's Tesseract data configuration unchanged. The bundled
    # Kitav folder contains Hebrew data and TSV config only; pointing the global
    # TESSDATA_PREFIX at it can hide eng.traineddata needed by HeOCR rereads.
    image_path = Path(sample['image'])
    out_dir = RESULTS / stamp / 'tesseract'
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        for psm in [6, 4]:
            try:
                config = f'--oem 1 --psm {psm}'
                text = pytesseract.image_to_string(im, lang='heb', config=config, timeout=35)
                data = pytesseract.image_to_data(im, lang='heb', config=config, output_type=Output.DICT, timeout=35)
                confs = []
                for val in data.get('conf', []):
                    try:
                        v = float(val)
                        if v >= 0: confs.append(v)
                    except Exception: pass
                results[f'page_psm_{psm}'] = {
                    'text': text, 'char_count': len(''.join(text.split())),
                    'word_count': len([x for x in text.split() if x]),
                    'mean_confidence': round(sum(confs)/len(confs), 2) if confs else None,
                    'confidence_is_not_accuracy': True, 'error': None}
            except Exception as exc:
                results[f'page_psm_{psm}'] = {'error': f'{type(exc).__name__}: {exc}'}
            (out_dir/'page_ocr.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        line_texts=[]
        line_errors=[]
        try:
            # Use crop coordinates from Kitav's segmentation; OCR each crop independently.
            from segmentation_lab.hybrid import segment_page_hybrid
            entries, diag = segment_page_hybrid(im)
            crop_dir = out_dir / 'line_crops'
            crop_dir.mkdir(exist_ok=True)
            max_crops = int(os.environ.get('KITAV_LAB_MAX_LINE_CROPS', '24'))
            selected_entries = entries[:max(1, min(max_crops, len(entries)))]
            for i, entry in enumerate(selected_entries, 1):
                crop = entry['crop']
                crop_path = crop_dir / f'line_{i:02d}.png'
                crop.save(crop_path)
                try:
                    txt = pytesseract.image_to_string(crop, lang='heb', config='--oem 1 --psm 7', timeout=12)
                    line_texts.append({'index': i, 'bbox': entry['bbox'], 'text': txt.strip(),
                                       'crop': str(crop_path.relative_to(ROOT))})
                except Exception as exc:
                    line_errors.append({'index': i, 'error': f'{type(exc).__name__}: {exc}'})
            (out_dir/'lines.json').write_text(json.dumps({'segmentation_diagnostics': diag,
                'lines': line_texts, 'errors': line_errors}, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception as exc:
            line_errors.append({'error': f'{type(exc).__name__}: {exc}'})
        all_text = '\n'.join(x.get('text','') for x in line_texts)
        (out_dir/'line_ocr.txt').write_text(all_text, encoding='utf-8')
        (out_dir/'page_ocr.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'status': 'success', 'version': tess.get('version'), 'path': tess.get('path'),
            'page_results': results, 'line_count': len(line_texts), 'line_crops_tested': len(line_texts) + len(line_errors),
            'line_crop_limit': int(os.environ.get('KITAV_LAB_MAX_LINE_CROPS', '24')), 'line_errors': line_errors,
            'line_text_preview': all_text[:6000], 'artifacts': str(out_dir)}


def run_worker(env_kind: str, sample: dict, stamp: str, r4d_geometry: Path | None = None) -> dict[str, Any]:
    out = RESULTS / stamp / env_kind
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'worker_result.json'

    if env_kind == 'heocr':
        exe = _venv_python('heocr')
        if not exe.is_file():
            return {'status': 'skipped', 'reason': 'סביבת HeOCR המבודדת לא הותקנה. הפעל התקנת_מנועים.bat; המעבדה אינה משתמשת בחבילת HeOCR מתוך סביבת Python הראשית.'}
        try:
            version_check = subprocess.run(
                [str(exe), '-c', 'import importlib.metadata; print(importlib.metadata.version("heocr"))'],
                capture_output=True, text=True, timeout=20)
            installed_version = version_check.stdout.strip() if version_check.returncode == 0 else 'unknown'
        except Exception:
            installed_version = 'unknown'
        if installed_version != '0.4.22':
            return {'status': 'skipped', 'reason': f'נדרשת HeOCR 0.4.22; נמצאה גרסה {installed_version}. הפעל התקנת_מנועים.bat.'}
        worker = ROOT / 'engines' / 'heocr_worker.py'
        args = [str(exe), str(worker), '--image', sample['image'], '--output', str(out),
                '--engine-root', str(ENGINE_ROOT), '--root', str(ROOT), '--max-lines', '0']
        tess_path = detect_tesseract().get('path')
        if tess_path:
            args += ['--tesseract', tess_path]
        if r4d_geometry and r4d_geometry.is_file():
            args += ['--r4d-geometry', str(r4d_geometry)]
        env = os.environ.copy()
        env['HEOCR_NO_UPDATE_CHECK'] = '1'
        env['HEOCR_MODELS'] = str(ROOT / 'models' / 'heocr-cache')
        env['HF_HUB_OFFLINE'] = '1'
        if tess_path:
            env['HEOCR_TESSERACT'] = str(tess_path)
        timeout = 1800
    elif env_kind == 'r4d':
        model_status = _model_inventory()
        missing = [key for key in ('r4d', 'a1', 'r3h') if not model_status.get(key, {}).get('verified')]
        if missing:
            return {'status': 'skipped', 'reason': 'מודלי R4d/A1/R3h אינם מופצים כרגע: היוצרים מציינים שהמשקולות נשמרות באחסון פרטי וה-DOI הישנים הם הפניות ארכיוניות. אם יש ברשותך עותק מורשה, העתק אותו ל-models/r4d; המעבדה תאמת גודל ו-SHA-256. אין לנסות להוריד מה-DOI הישן.'}
        if os.name == 'nt':
            status_path = ROOT / 'kraken_wsl_status.json'
            if not status_path.is_file():
                return {'status': 'skipped', 'reason': 'סביבת Kraken ב-WSL2 לא הותקנה. הפעל התקנת_Kraken_WSL.bat.'}
            worker = ROOT / 'scripts' / 'run_r4d_wsl.ps1'
            powershell = shutil.which('powershell.exe') or shutil.which('powershell')
            if not powershell:
                return {'status': 'skipped', 'reason': 'PowerShell אינו זמין להפעלת Kraken ב-WSL2.'}
            args = [powershell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(worker),
                    '-Image', sample['image'], '-Output', str(out)]
            env = os.environ.copy()
            timeout = 3600
        else:
            exe = _venv_python('r4d')
            if not exe.is_file():
                home_env = Path.home() / '.venvs' / 'kitav-r4d' / 'bin' / 'python'
                if home_env.is_file():
                    exe = home_env
            if not exe.is_file():
                return {'status': 'skipped', 'reason': 'סביבת Linux/WSL של Kraken אינה מותקנת. הרץ scripts/install_kraken_wsl.sh.'}
            worker = ROOT / 'engines' / 'r4d_worker.py'
            args = [str(exe), str(worker), '--image', sample['image'], '--output', str(out),
                    '--model-dir', str(MODEL_DIR_R4D), '--manifest', str(MODEL_MANIFEST), '--device', 'cpu']
            env = os.environ.copy()
            timeout = 3600
    else:
        return {'status': 'skipped', 'reason': f'Unknown worker kind: {env_kind}'}

    try:
        completed = subprocess.run(args, cwd=str(ROOT), env=env, capture_output=True, text=True,
                                   encoding='utf-8', errors='replace', timeout=timeout)
        (out / 'stdout.log').write_text(completed.stdout or '', encoding='utf-8')
        (out / 'stderr.log').write_text(completed.stderr or '', encoding='utf-8')
        if target.is_file():
            data = json.loads(target.read_text(encoding='utf-8'))
            data['return_code'] = completed.returncode
            if completed.returncode != 0 and data.get('status') == 'success':
                data['status'] = 'error'
            data['artifacts_dir'] = str(out)
            return data
        return {'status': 'error', 'return_code': completed.returncode,
                'reason': (completed.stderr or completed.stdout or 'Worker did not produce output')[-5000:]}
    except subprocess.TimeoutExpired:
        return {'status': 'timeout', 'reason': 'ההרצה חרגה ממגבלת הזמן והופסקה'}
    except Exception as exc:
        return {'status': 'error', 'reason': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc()}


def make_report(stamp: str, inventory: dict, sample: dict, local: dict, hybrid: dict, selection: dict, tess: dict, heocr: dict, r4d: dict) -> Path:
    import html
    report_dir = RESULTS / stamp
    report_dir.mkdir(parents=True, exist_ok=True)
    data = {'created': datetime.now().isoformat(timespec='seconds'), 'version': '0.4.4',
            'sample': {'id': sample['sample_id'], 'path': str(Path(sample['image']).resolve().relative_to(ROOT.resolve())),
                       'sha256': sha256(Path(sample['image']))},
            'environment': inventory, 'engines': {'kitav_local_segmentation': local, 'kitav_hybrid_segmentation': hybrid, 'automatic_selection': selection,
                'tesseract': tess, 'heocr': heocr, 'r4d': r4d},
            'scope_note': 'This is a diagnostic engineering run. There is no verified human transcription ground truth; OCR accuracy and line segmentation F1 cannot be computed.'}
    (report_dir/'results.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    def status_badge(obj):
        st=obj.get('status','unknown')
        labels={'success':'הצליח','skipped':'דולג','error':'נכשל','timeout':'חרג מזמן'}
        color={'success':'#dff3e5','skipped':'#edf0f4','error':'#fce4e4','timeout':'#fff0d3'}.get(st,'#edf0f4')
        return f'<span style="background:{color};padding:4px 9px;border-radius:20px">{labels.get(st,st)}</span>'
    def json_pre(obj): return html.escape(json.dumps(obj, ensure_ascii=False, indent=2)[:18000])
    body=f"""<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>דוח מעבדת Kitav</title><style>
body{{font-family:Arial,sans-serif;background:#f3f5f8;color:#182230;margin:0;padding:22px;line-height:1.65}}main{{max-width:1100px;margin:auto}}section,.card{{background:#fff;border:1px solid #dce2e9;border-radius:13px;padding:17px;margin:13px 0}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}}pre{{direction:ltr;text-align:left;white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f7f9;padding:12px;border-radius:8px;font-size:12px}}code{{direction:ltr;unicode-bidi:embed}}.muted{{color:#586576}}a{{color:#1457a6}}h1{{margin-bottom:4px}}
</style><main><h1>דוח סביבת מעבדת Kitav</h1><p class="muted">נוצר: {html.escape(data['created'])} · גרסת מעבדה 0.4.4 · דוגמה: {html.escape(sample['sample_id'])}</p>
<section><h2>היקף ואמינות</h2><p><b>אין סימון אמת אנושי למכתב הזה.</b> לכן הדוח אינו מציג F1, CER או WER. ביטחון Tesseract הוא ציון פנימי של המנוע ואינו אחוז דיוק.</p><p>SHA-256: <code>{data['sample']['sha256']}</code></p></section>
<div class="grid"><div class="card"><h3>מנוע חלוקה מקומי — בסיס</h3>{status_badge(local)}<p>אזורי שורה: <b>{local.get('line_count','—')}</b></p><p>{html.escape(str(local.get('error') or ''))}</p>{('<a href="'+html.escape(Path(local['preview']).relative_to(report_dir).as_posix())+'">פתיחת Overlay</a>') if local.get('preview') and Path(local['preview']).is_file() else ''}</div>
<div class="card"><h3>מנוע משולב חדש</h3>{status_badge(hybrid)}<p>אזורי שורה: <b>{hybrid.get('line_count','—')}</b></p><p>ציון מבני: {hybrid.get('diagnostics',{}).get('page_structural_score','—')}</p><p>{html.escape(str(hybrid.get('error') or ''))}</p>{('<a href="'+html.escape(Path(hybrid['preview']).relative_to(report_dir).as_posix())+'">פתיחת Overlay</a>') if hybrid.get('preview') and Path(hybrid['preview']).is_file() else ''} {('<br><a href="'+html.escape(Path(hybrid['contact_sheet']).relative_to(report_dir).as_posix())+'">פתיחת חיתוכי שורות</a>') if hybrid.get('contact_sheet') and Path(hybrid['contact_sheet']).is_file() else ''}</div>
<div class="card"><h3>בחירה אוטומטית</h3><p><b>{html.escape(str(selection.get('selected_engine') or 'אין'))}</b></p><p>{html.escape(str(selection.get('reason') or ''))}</p><p class="muted">{html.escape(str(selection.get('warning') or ''))}</p></div>
<div class="card"><h3>Tesseract עברית</h3>{status_badge(tess)}<p>גרסה: {html.escape(str(tess.get('version','—')))}</p><p>שורות: {tess.get('line_count','—')}</p></div>
<div class="card"><h3>HeOCR 0.4.22 — סביבת Windows</h3>{status_badge(heocr)}<p>{html.escape(str(heocr.get('reason') or heocr.get('note') or ''))}</p><p>גרסה: {html.escape(str(heocr.get('version','—')))} · חיתוכים שסופקו: {heocr.get('line_count_supplied','—')} · קריאות שורה מוצלחות: {heocr.get('line_read_success_count','—')}</p></div>
<div class="card"><h3>Kraken / R4d + A1 + R3h</h3>{status_badge(r4d)}<p>{html.escape(str(r4d.get('reason') or r4d.get('note') or ''))}</p><p>שורות: {r4d.get('line_count','—')}</p><p>{html.escape(str(r4d.get('recognition_scope_warning') or ''))}</p></div></div>
<section><h2>סביבת הרצה</h2><pre>{json_pre(inventory)}</pre></section>
<section><h2>תוצאות חלוקה מקומית — מנוע בסיס</h2><pre>{json_pre(local)}</pre></section>
<section><h2>תוצאות מנוע החלוקה המשולב</h2><pre>{json_pre(hybrid)}</pre></section>
<section><h2>החלטת הנתב האוטומטי</h2><pre>{json_pre(selection)}</pre></section>
<section><h2>תוצאות OCR</h2><h3>Tesseract</h3><pre>{json_pre(tess)}</pre><h3>HeOCR</h3><pre>{json_pre(heocr)}</pre></section>
<section><h2>R4d</h2><pre>{json_pre(r4d)}</pre></section>
<section><h2>הערת שימוש</h2><p>הדוח נועד לאבחון סביבת המעבדה ולשמירת תוצאות הרצה. אין להשתמש בתוצאה שנבחרה כטקסט מאומת. יש לתקן ולסמן ידנית מספר עמודים לפני חישוב מדדי דיוק.</p></section></main></html>"""
    path=report_dir/'report.html'; path.write_text(body, encoding='utf-8')
    return path


def run_all(image_path: Path) -> int:
    image_path = image_path.expanduser().resolve()
    if not image_path.is_file():
        print(f'קובץ התמונה לא נמצא: {image_path}', file=sys.stderr); return 2
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    (RESULTS/stamp).mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    inventory = env_inventory()
    try:
        sample = ensure_sample_dataset(image_path)
    except Exception as exc:
        print(f'לא ניתן לרשום את התמונה במאגר המקומי: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    outcomes = []
    try: local = run_local_segmentation(sample, stamp)
    except Exception as exc: local = {'status':'error','reason':str(exc),'traceback':traceback.format_exc()}
    try: hybrid = run_hybrid_segmentation(sample, stamp)
    except Exception as exc: hybrid = {'status':'error','reason':str(exc),'traceback':traceback.format_exc()}
    selection = select_segmentation(local, hybrid)
    (RESULTS/stamp/'automatic_selection.json').write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding='utf-8')
    try: tess = run_tesseract(sample, hybrid, stamp)
    except Exception as exc: tess = {'status':'error','reason':str(exc),'traceback':traceback.format_exc()}
    # Separate engines are opt-in only in the sense of installation; the test run discovers them automatically.
    # Run R4d first; if it succeeds, feed its polygons to HeOCR so the same
    # page can be recognized from R4d crops as well as Kitav's local crops.
    r4d = run_worker('r4d', sample, stamp)
    r4d_geometry = (RESULTS / stamp / 'r4d' / 'geometry.json')
    heocr = run_worker('heocr', sample, stamp, r4d_geometry=r4d_geometry if r4d_geometry.is_file() else None)
    report = make_report(stamp, inventory, sample, local, hybrid, selection, tess, heocr, r4d)
    latest = RESULTS/'latest.txt'; latest.write_text(str(report.relative_to(ROOT)), encoding='utf-8')
    summary = {'report': str(report), 'sample_sha256': sha256(Path(sample['image'])),
               'local_lines': local.get('line_count'), 'hybrid_lines': hybrid.get('line_count'), 'hybrid_score': hybrid.get('diagnostics',{}).get('page_structural_score'), 'selected_engine': selection.get('selected_engine'), 'tesseract_status': tess.get('status'),
               'heocr_status': heocr.get('status'), 'r4d_status': r4d.get('status')}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if local.get('status') == 'success' and hybrid.get('status') == 'success' else 1


def doctor() -> int:
    inv = env_inventory()
    print(json.dumps(inv, ensure_ascii=False, indent=2))
    return 0 if inv['modules'].get('PIL') and inv['modules'].get('numpy') and inv['modules'].get('cv2') else 1

if __name__ == '__main__':
    ap=argparse.ArgumentParser(description='Kitav offline OCR research lab')
    ap.add_argument('command', nargs='?', choices=['doctor','run'], default='doctor')
    ap.add_argument('--image', type=Path, help='תמונה מקומית לבדיקה; אינה נשלחת החוצה')
    args=ap.parse_args()
    if args.command == 'doctor':
        raise SystemExit(doctor())
    if args.image is None:
        ap.error('הפקודה run דורשת --image PATH')
    raise SystemExit(run_all(args.image))
, combined))
            tessdata_match = re.search(r"""List of available languages in ["'](.+?)["']""", combined)
            tessdata_dir = Path(tessdata_match.group(1)).expanduser() if tessdata_match else None
            tsv_config = bool(tessdata_dir and (tessdata_dir / 'configs' / 'tsv').is_file())
            return {'available': v.returncode == 0, 'path': candidate,
                    'version': (v.stdout or v.stderr).splitlines()[0] if v.returncode == 0 else None,
                    'hebrew_data': hebrew, 'languages_output': combined[-3000:],
                    'tessdata_dir': str(tessdata_dir) if tessdata_dir else None,
                    'tsv_config': tsv_config,
                    'command_ok': v.returncode == 0}
        except Exception as exc:
            continue
    return {'available': False, 'path': None, 'version': None, 'hebrew_data': False,
            'note': 'Tesseract לא נמצא ב-PATH. אפשר להגדיר TESSERACT_CMD.'}


def _venv_python(kind: str) -> Path:
    if os.name == 'nt':
        return ROOT / f'.venv-{kind}' / 'Scripts' / 'python.exe'
    return ROOT / f'.venv-{kind}' / 'bin' / 'python'


def _model_inventory() -> dict[str, Any]:
    try:
        manifest = json.loads(MODEL_MANIFEST.read_text(encoding='utf-8'))
    except Exception as exc:
        return {'manifest_error': f'{type(exc).__name__}: {exc}'}
    status = {}
    for item in manifest.get('models', []):
        path = MODEL_DIR_R4D / item['filename']
        exists = path.is_file()
        verified = False
        actual_sha = None
        if exists:
            try:
                actual_sha = sha256(path)
                verified = path.stat().st_size == item['size_bytes'] and actual_sha == item['sha256']
            except Exception:
                pass
        status[item['id']] = {'exists': exists, 'verified': verified,
                              'publication_status': item.get('publication_status', 'unknown'),
                              'weight_access': item.get('weight_access', 'unknown'),
                              'downloadable_from_archival_doi': item.get('downloadable_from_archival_doi', False),
                              'path': str(path), 'expected_sha256': item.get('sha256'),
                              'actual_sha256': actual_sha}
    return status


def env_inventory() -> dict[str, Any]:
    modules = {}
    for name in ['PIL','numpy','cv2','pytesseract','onnxruntime','torch','kraken','heocr','heocr_engine']:
        try: modules[name] = bool(importlib.util.find_spec(name))
        except Exception: modules[name] = False
    interpreters = {}
    for key in ['lab', 'heocr', 'r4d']:
        p = _venv_python(key) if key != 'lab' else (ROOT / '.venv-lab' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python'))
        if key == 'r4d' and os.name != 'nt' and not p.is_file():
            wsl_home_env = Path.home() / '.venvs' / 'kitav-r4d' / 'bin' / 'python'
            if wsl_home_env.is_file():
                p = wsl_home_env
        interpreters[key] = {'path': str(p), 'exists': p.is_file()}
    heocr_env = interpreters['heocr']
    if heocr_env['exists']:
        try:
            exe = Path(heocr_env['path'])
            check = subprocess.run([str(exe), '-c', 'import importlib.metadata; print(importlib.metadata.version("heocr"))'],
                                   capture_output=True, text=True, timeout=20)
            heocr_env['version'] = check.stdout.strip() if check.returncode == 0 else None
        except Exception as exc:
            heocr_env['version_error'] = f'{type(exc).__name__}: {exc}'
    if heocr_env.get('exists'):
        try:
            probe_script = ROOT / 'engines' / 'heocr_environment_check.py'
            probe_env = os.environ.copy()
            probe_env['HEOCR_MODELS'] = str(ROOT / 'models' / 'heocr-cache')
            probe_env['HEOCR_NO_UPDATE_CHECK'] = '1'
            probe_env['HF_HUB_OFFLINE'] = '1'
            probe_args = [heocr_env['path'], str(probe_script), '--root', str(ROOT), '--output',
                          str(ROOT / 'results' / 'heocr_environment_check.json')]
            tess_path = detect_tesseract().get('path')
            if tess_path:
                probe_args += ['--tesseract', str(tess_path)]
            probe = subprocess.run(probe_args, capture_output=True, text=True, encoding='utf-8',
                                   errors='replace', timeout=90, env=probe_env)
            if probe.stdout.strip():
                try:
                    interpreters['heocr']['probe'] = json.loads(probe.stdout)
                except json.JSONDecodeError:
                    interpreters['heocr']['probe_output'] = probe.stdout[-4000:]
            interpreters['heocr']['probe_return_code'] = probe.returncode
            if probe.stderr.strip():
                interpreters['heocr']['probe_stderr'] = probe.stderr[-2000:]
        except Exception as exc:
            interpreters['heocr']['probe_error'] = f'{type(exc).__name__}: {exc}'
    wsl_status_path = ROOT / 'kraken_wsl_status.json'
    try:
        wsl_status = json.loads(wsl_status_path.read_text(encoding='utf-8')) if wsl_status_path.is_file() else {'status': 'not_configured'}
    except Exception as exc:
        wsl_status = {'status': 'invalid_status_file', 'reason': str(exc)}
    return {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
            'modules': modules, 'tesseract': detect_tesseract(), 'separate_envs': interpreters,
            'heocr_environment': heocr_env, 'kraken_wsl': wsl_status,
            'models': _model_inventory(),
            'model_note': 'R4d/A1/R3h are unpublished/private according to official release status. Authorized local copies are still checked by size and SHA-256; R3h is not validated for human cursive handwriting.'}


def append_log(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(text.rstrip() + '\n')


def ensure_sample_dataset(image_path: Path) -> dict[str, Any]:
    """Register a user-supplied image in a local-only workspace without overwriting it.

    The public repository intentionally contains no personal document samples.
    A stable opaque ID is derived from the image bytes, not from its filename.
    """
    image_path = image_path.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    sys.path.insert(0, str(ENGINE_ROOT))
    from segmentation_lab.io import create_workspace, register_image, load_dataset

    digest = sha256(image_path)
    sample_id = f"page_{digest[:12]}"
    dataset_id = sample_id
    create_workspace(WORKSPACE)
    dataset_dir = WORKSPACE / 'datasets' / dataset_id
    if (dataset_dir / 'manifest.json').is_file():
        _, manifest = load_dataset(WORKSPACE, dataset_id)
        found = any(item.get('id') == sample_id for item in manifest.get('items', []))
        if not found:
            register_image(WORKSPACE, dataset_id, image_path, sample_id, 'unlabelled',
                           {'label': 'User-provided local document', 'privacy': 'local_only'})
    else:
        register_image(WORKSPACE, dataset_id, image_path, sample_id, 'unlabelled',
                       {'label': 'User-provided local document', 'privacy': 'local_only'})
    _, manifest = load_dataset(WORKSPACE, dataset_id)
    item = next(item for item in manifest['items'] if item.get('id') == sample_id)
    copied_image = (dataset_dir / item['image']).resolve()
    return {'dataset_id': dataset_id, 'sample_id': sample_id, 'manifest_item': item,
            'image': str(copied_image), 'sha256': digest}


def run_local_segmentation(sample: dict, stamp: str) -> dict[str, Any]:
    from segmentation_lab.runner import run_current_local
    run_id = f'{stamp}_kitav_local'
    result = run_current_local(WORKSPACE, ENGINE_ROOT, sample['dataset_id'], run_id, 'all')
    run_dir = Path(result['run_dir'])
    record = json.loads((run_dir / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()[0])
    preview = run_dir / record.get('preview', '')
    report_preview = RESULTS / stamp / 'kitav_local_overlay.png'
    if preview.is_file():
        report_preview.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(preview, report_preview)
    return {'status': 'success' if not record.get('error') else 'error', 'run_id': run_id,
            'line_count': len(record.get('predictions', [])), 'diagnostics': record.get('diagnostics', {}),
            'preview': str(report_preview) if report_preview.is_file() else None, 'error': record.get('error'),
            'predictions': record.get('predictions', [])}



def run_hybrid_segmentation(sample: dict, stamp: str) -> dict[str, Any]:
    from segmentation_lab.runner import run_hybrid_local
    run_id = f'{stamp}_hybrid'
    result = run_hybrid_local(WORKSPACE, ENGINE_ROOT, sample['dataset_id'], run_id, 'all')
    run_dir = Path(result['run_dir'])
    record = json.loads((run_dir / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()[0])
    preview = run_dir / record.get('preview', '')
    report_preview = RESULTS / stamp / 'hybrid_overlay.png'
    if preview.is_file():
        report_preview.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(preview, report_preview)
    # Build a visual contact sheet of all line crops, retaining reading order.
    crop_paths = [run_dir / item.get('crop', '') for item in record.get('predictions', [])]
    contact = RESULTS / stamp / 'hybrid_line_crops.png'
    if crop_paths:
        from PIL import ImageDraw
        thumbs = []
        for index, crop_path in enumerate(crop_paths, 1):
            if not crop_path.is_file():
                continue
            with Image.open(crop_path) as opened:
                crop = opened.convert('RGB')
                crop.thumbnail((680, 92))
            card = Image.new('RGB', (700, 118), 'white')
            draw = ImageDraw.Draw(card)
            draw.text((7, 4), f"H{index:02d}", fill=(170, 0, 0))
            card.paste(crop, (7, 22))
            thumbs.append(card)
        columns = 2
        rows = (len(thumbs) + columns - 1) // columns
        sheet = Image.new('RGB', (columns * 700, rows * 118), (235, 235, 235))
        for i, card in enumerate(thumbs):
            sheet.paste(card, ((i % columns) * 700, (i // columns) * 118))
        contact.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(contact, format='PNG', optimize=True)
    return {'status': 'success' if not record.get('error') else 'error',
            'run_id': run_id, 'line_count': len(record.get('predictions', [])),
            'diagnostics': record.get('diagnostics', {}),
            'preview': str(report_preview) if report_preview.is_file() else None,
            'contact_sheet': str(contact) if contact.is_file() else None,
            'error': record.get('error'), 'predictions': record.get('predictions', [])}



def select_segmentation(local: dict, hybrid: dict) -> dict[str, Any]:
    """Choose the preferred available segmentation without asking the user.

    The choice is based on internal structural agreement only. It is not an
    accuracy estimate and is intentionally conservative when the hybrid engine
    reports weak agreement or severe review flags.
    """
    local_ok = local.get('status') == 'success' and int(local.get('line_count') or 0) > 0
    hybrid_ok = hybrid.get('status') == 'success' and int(hybrid.get('line_count') or 0) > 0
    hdiag = hybrid.get('diagnostics') or {}
    hscore = float(hdiag.get('page_structural_score') or 0.0)
    hlines = int(hybrid.get('line_count') or 0)
    review_count = int(hdiag.get('review_line_count') or 0)
    review_ratio = review_count / max(1, hlines)
    local_lines = int(local.get('line_count') or 0)
    count_delta_ratio = abs(hlines - local_lines) / max(1, hlines, local_lines)
    local_predictions = local.get('predictions') if isinstance(local.get('predictions'), list) else []
    hybrid_predictions = hybrid.get('predictions') if isinstance(hybrid.get('predictions'), list) else []
    center_deltas = []
    if local_lines == hlines and local_lines and len(local_predictions) == len(hybrid_predictions):
        for old, new in zip(local_predictions, hybrid_predictions):
            old_box, new_box = old.get('bbox'), new.get('bbox')
            new_center = new.get('center_y')
            if isinstance(old_box, list) and len(old_box) == 4 and new_center is not None:
                old_center = (float(old_box[1]) + float(old_box[3])) / 2.0
                center_deltas.append(abs(old_center - float(new_center)))
    pitch = float(hdiag.get('estimated_pitch_px') or 28.0)
    center_tolerance = max(5.0, pitch * 0.36)
    center_agreement = (sum(1 for d in center_deltas if d <= center_tolerance) / len(center_deltas)
                        if center_deltas else None)
    mean_center_delta = (sum(center_deltas) / len(center_deltas)) if center_deltas else None
    max_center_delta = max(center_deltas) if center_deltas else None

    # Hybrid is preferred only when several independent image views agree,
    # its page structural score is adequate, line-level review flags are limited,
    # and it does not sharply diverge from the existing local segmenter.
    views = (hdiag.get('views') or {}).get('view_names') or []
    supporting = float(hdiag.get('mean_support_ratio') or 0.0)
    center_ok = center_agreement is None or center_agreement >= 0.70
    acceptable_hybrid = (hybrid_ok and hscore >= 72.0 and supporting >= 0.70
                         and review_ratio <= 0.30 and len(views) >= 3 and center_ok)
    if acceptable_hybrid:
        selected = 'hybrid_multiview'
        reason = 'החלוקה המשולבת נבחרה: קיימת הסכמה בין כמה תצוגות והמדדים המבניים עברו את ספי הבטיחות.'
    elif local_ok:
        selected = 'legacy_local_fallback'
        reason = 'החלוקה המשולבת לא עמדה בספי הבחירה; נבחר מנוע החלוקה המקומי הקודם כחלופת גיבוי.'
    elif hybrid_ok:
        selected = 'hybrid_multiview_low_confidence'
        reason = 'רק החלוקה המשולבת הייתה זמינה; התוצאה נשמרה אך סומנה לבדיקה בגלל ביטחון מבני נמוך.'
    else:
        selected = None
        reason = 'לא התקבלה חלוקת שורות תקינה מאף אחד מהמנועים הזמינים.'
    return {
        'selected_engine': selected, 'reason': reason,
        'hybrid_structural_score': round(hscore, 2),
        'hybrid_review_lines': review_count, 'hybrid_review_ratio': round(review_ratio, 4),
        'legacy_line_count': local_lines, 'hybrid_line_count': hlines,
        'line_count_delta_ratio': round(count_delta_ratio, 4),
        'hybrid_support_ratio': round(supporting, 4), 'views_used': views,
        'mean_center_delta_vs_legacy_px': round(mean_center_delta, 3) if mean_center_delta is not None else None,
        'max_center_delta_vs_legacy_px': round(max_center_delta, 3) if max_center_delta is not None else None,
        'center_agreement_ratio': round(center_agreement, 4) if center_agreement is not None else None,
        'center_agreement_tolerance_px': round(center_tolerance, 2),
        'warning': 'הבחירה מבוססת על הסכמה מבנית פנימית בלבד. ללא סימון אמת אנושי אין בכך הוכחת דיוק.',
    }


def run_tesseract(sample: dict, local_result: dict, stamp: str) -> dict[str, Any]:
    import pytesseract
    from pytesseract import Output
    from PIL import Image
    tess = detect_tesseract()
    if not tess.get('available') or not tess.get('hebrew_data'):
        return {'status': 'skipped', 'reason': 'Tesseract או נתוני עברית לא זמינים', 'tesseract': tess}
    pytesseract.pytesseract.tesseract_cmd = tess['path']
    # Keep the host's Tesseract data configuration unchanged. The bundled
    # Kitav folder contains Hebrew data and TSV config only; pointing the global
    # TESSDATA_PREFIX at it can hide eng.traineddata needed by HeOCR rereads.
    image_path = Path(sample['image'])
    out_dir = RESULTS / stamp / 'tesseract'
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        for psm in [6, 4]:
            try:
                config = f'--oem 1 --psm {psm}'
                text = pytesseract.image_to_string(im, lang='heb', config=config, timeout=35)
                data = pytesseract.image_to_data(im, lang='heb', config=config, output_type=Output.DICT, timeout=35)
                confs = []
                for val in data.get('conf', []):
                    try:
                        v = float(val)
                        if v >= 0: confs.append(v)
                    except Exception: pass
                results[f'page_psm_{psm}'] = {
                    'text': text, 'char_count': len(''.join(text.split())),
                    'word_count': len([x for x in text.split() if x]),
                    'mean_confidence': round(sum(confs)/len(confs), 2) if confs else None,
                    'confidence_is_not_accuracy': True, 'error': None}
            except Exception as exc:
                results[f'page_psm_{psm}'] = {'error': f'{type(exc).__name__}: {exc}'}
            (out_dir/'page_ocr.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        line_texts=[]
        line_errors=[]
        try:
            # Use crop coordinates from Kitav's segmentation; OCR each crop independently.
            from segmentation_lab.hybrid import segment_page_hybrid
            entries, diag = segment_page_hybrid(im)
            crop_dir = out_dir / 'line_crops'
            crop_dir.mkdir(exist_ok=True)
            max_crops = int(os.environ.get('KITAV_LAB_MAX_LINE_CROPS', '24'))
            selected_entries = entries[:max(1, min(max_crops, len(entries)))]
            for i, entry in enumerate(selected_entries, 1):
                crop = entry['crop']
                crop_path = crop_dir / f'line_{i:02d}.png'
                crop.save(crop_path)
                try:
                    txt = pytesseract.image_to_string(crop, lang='heb', config='--oem 1 --psm 7', timeout=12)
                    line_texts.append({'index': i, 'bbox': entry['bbox'], 'text': txt.strip(),
                                       'crop': str(crop_path.relative_to(ROOT))})
                except Exception as exc:
                    line_errors.append({'index': i, 'error': f'{type(exc).__name__}: {exc}'})
            (out_dir/'lines.json').write_text(json.dumps({'segmentation_diagnostics': diag,
                'lines': line_texts, 'errors': line_errors}, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception as exc:
            line_errors.append({'error': f'{type(exc).__name__}: {exc}'})
        all_text = '\n'.join(x.get('text','') for x in line_texts)
        (out_dir/'line_ocr.txt').write_text(all_text, encoding='utf-8')
        (out_dir/'page_ocr.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'status': 'success', 'version': tess.get('version'), 'path': tess.get('path'),
            'page_results': results, 'line_count': len(line_texts), 'line_crops_tested': len(line_texts) + len(line_errors),
            'line_crop_limit': int(os.environ.get('KITAV_LAB_MAX_LINE_CROPS', '24')), 'line_errors': line_errors,
            'line_text_preview': all_text[:6000], 'artifacts': str(out_dir)}


def run_worker(env_kind: str, sample: dict, stamp: str, r4d_geometry: Path | None = None) -> dict[str, Any]:
    out = RESULTS / stamp / env_kind
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'worker_result.json'

    if env_kind == 'heocr':
        exe = _venv_python('heocr')
        if not exe.is_file():
            return {'status': 'skipped', 'reason': 'סביבת HeOCR המבודדת לא הותקנה. הפעל התקנת_מנועים.bat; המעבדה אינה משתמשת בחבילת HeOCR מתוך סביבת Python הראשית.'}
        try:
            version_check = subprocess.run(
                [str(exe), '-c', 'import importlib.metadata; print(importlib.metadata.version("heocr"))'],
                capture_output=True, text=True, timeout=20)
            installed_version = version_check.stdout.strip() if version_check.returncode == 0 else 'unknown'
        except Exception:
            installed_version = 'unknown'
        if installed_version != '0.4.22':
            return {'status': 'skipped', 'reason': f'נדרשת HeOCR 0.4.22; נמצאה גרסה {installed_version}. הפעל התקנת_מנועים.bat.'}
        worker = ROOT / 'engines' / 'heocr_worker.py'
        args = [str(exe), str(worker), '--image', sample['image'], '--output', str(out),
                '--engine-root', str(ENGINE_ROOT), '--root', str(ROOT), '--max-lines', '0']
        tess_path = detect_tesseract().get('path')
        if tess_path:
            args += ['--tesseract', tess_path]
        if r4d_geometry and r4d_geometry.is_file():
            args += ['--r4d-geometry', str(r4d_geometry)]
        env = os.environ.copy()
        env['HEOCR_NO_UPDATE_CHECK'] = '1'
        env['HEOCR_MODELS'] = str(ROOT / 'models' / 'heocr-cache')
        env['HF_HUB_OFFLINE'] = '1'
        if tess_path:
            env['HEOCR_TESSERACT'] = str(tess_path)
        timeout = 1800
    elif env_kind == 'r4d':
        model_status = _model_inventory()
        missing = [key for key in ('r4d', 'a1', 'r3h') if not model_status.get(key, {}).get('verified')]
        if missing:
            return {'status': 'skipped', 'reason': 'מודלי R4d/A1/R3h אינם מופצים כרגע: היוצרים מציינים שהמשקולות נשמרות באחסון פרטי וה-DOI הישנים הם הפניות ארכיוניות. אם יש ברשותך עותק מורשה, העתק אותו ל-models/r4d; המעבדה תאמת גודל ו-SHA-256. אין לנסות להוריד מה-DOI הישן.'}
        if os.name == 'nt':
            status_path = ROOT / 'kraken_wsl_status.json'
            if not status_path.is_file():
                return {'status': 'skipped', 'reason': 'סביבת Kraken ב-WSL2 לא הותקנה. הפעל התקנת_Kraken_WSL.bat.'}
            worker = ROOT / 'scripts' / 'run_r4d_wsl.ps1'
            powershell = shutil.which('powershell.exe') or shutil.which('powershell')
            if not powershell:
                return {'status': 'skipped', 'reason': 'PowerShell אינו זמין להפעלת Kraken ב-WSL2.'}
            args = [powershell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(worker),
                    '-Image', sample['image'], '-Output', str(out)]
            env = os.environ.copy()
            timeout = 3600
        else:
            exe = _venv_python('r4d')
            if not exe.is_file():
                home_env = Path.home() / '.venvs' / 'kitav-r4d' / 'bin' / 'python'
                if home_env.is_file():
                    exe = home_env
            if not exe.is_file():
                return {'status': 'skipped', 'reason': 'סביבת Linux/WSL של Kraken אינה מותקנת. הרץ scripts/install_kraken_wsl.sh.'}
            worker = ROOT / 'engines' / 'r4d_worker.py'
            args = [str(exe), str(worker), '--image', sample['image'], '--output', str(out),
                    '--model-dir', str(MODEL_DIR_R4D), '--manifest', str(MODEL_MANIFEST), '--device', 'cpu']
            env = os.environ.copy()
            timeout = 3600
    else:
        return {'status': 'skipped', 'reason': f'Unknown worker kind: {env_kind}'}

    try:
        completed = subprocess.run(args, cwd=str(ROOT), env=env, capture_output=True, text=True,
                                   encoding='utf-8', errors='replace', timeout=timeout)
        (out / 'stdout.log').write_text(completed.stdout or '', encoding='utf-8')
        (out / 'stderr.log').write_text(completed.stderr or '', encoding='utf-8')
        if target.is_file():
            data = json.loads(target.read_text(encoding='utf-8'))
            data['return_code'] = completed.returncode
            if completed.returncode != 0 and data.get('status') == 'success':
                data['status'] = 'error'
            data['artifacts_dir'] = str(out)
            return data
        return {'status': 'error', 'return_code': completed.returncode,
                'reason': (completed.stderr or completed.stdout or 'Worker did not produce output')[-5000:]}
    except subprocess.TimeoutExpired:
        return {'status': 'timeout', 'reason': 'ההרצה חרגה ממגבלת הזמן והופסקה'}
    except Exception as exc:
        return {'status': 'error', 'reason': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc()}


def make_report(stamp: str, inventory: dict, sample: dict, local: dict, hybrid: dict, selection: dict, tess: dict, heocr: dict, r4d: dict) -> Path:
    import html
    report_dir = RESULTS / stamp
    report_dir.mkdir(parents=True, exist_ok=True)
    data = {'created': datetime.now().isoformat(timespec='seconds'), 'version': '0.4.4',
            'sample': {'id': sample['sample_id'], 'path': str(Path(sample['image']).resolve().relative_to(ROOT.resolve())),
                       'sha256': sha256(Path(sample['image']))},
            'environment': inventory, 'engines': {'kitav_local_segmentation': local, 'kitav_hybrid_segmentation': hybrid, 'automatic_selection': selection,
                'tesseract': tess, 'heocr': heocr, 'r4d': r4d},
            'scope_note': 'This is a diagnostic engineering run. There is no verified human transcription ground truth; OCR accuracy and line segmentation F1 cannot be computed.'}
    (report_dir/'results.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    def status_badge(obj):
        st=obj.get('status','unknown')
        labels={'success':'הצליח','skipped':'דולג','error':'נכשל','timeout':'חרג מזמן'}
        color={'success':'#dff3e5','skipped':'#edf0f4','error':'#fce4e4','timeout':'#fff0d3'}.get(st,'#edf0f4')
        return f'<span style="background:{color};padding:4px 9px;border-radius:20px">{labels.get(st,st)}</span>'
    def json_pre(obj): return html.escape(json.dumps(obj, ensure_ascii=False, indent=2)[:18000])
    body=f"""<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>דוח מעבדת Kitav</title><style>
body{{font-family:Arial,sans-serif;background:#f3f5f8;color:#182230;margin:0;padding:22px;line-height:1.65}}main{{max-width:1100px;margin:auto}}section,.card{{background:#fff;border:1px solid #dce2e9;border-radius:13px;padding:17px;margin:13px 0}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}}pre{{direction:ltr;text-align:left;white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f7f9;padding:12px;border-radius:8px;font-size:12px}}code{{direction:ltr;unicode-bidi:embed}}.muted{{color:#586576}}a{{color:#1457a6}}h1{{margin-bottom:4px}}
</style><main><h1>דוח סביבת מעבדת Kitav</h1><p class="muted">נוצר: {html.escape(data['created'])} · גרסת מעבדה 0.4.4 · דוגמה: {html.escape(sample['sample_id'])}</p>
<section><h2>היקף ואמינות</h2><p><b>אין סימון אמת אנושי למכתב הזה.</b> לכן הדוח אינו מציג F1, CER או WER. ביטחון Tesseract הוא ציון פנימי של המנוע ואינו אחוז דיוק.</p><p>SHA-256: <code>{data['sample']['sha256']}</code></p></section>
<div class="grid"><div class="card"><h3>מנוע חלוקה מקומי — בסיס</h3>{status_badge(local)}<p>אזורי שורה: <b>{local.get('line_count','—')}</b></p><p>{html.escape(str(local.get('error') or ''))}</p>{('<a href="'+html.escape(Path(local['preview']).relative_to(report_dir).as_posix())+'">פתיחת Overlay</a>') if local.get('preview') and Path(local['preview']).is_file() else ''}</div>
<div class="card"><h3>מנוע משולב חדש</h3>{status_badge(hybrid)}<p>אזורי שורה: <b>{hybrid.get('line_count','—')}</b></p><p>ציון מבני: {hybrid.get('diagnostics',{}).get('page_structural_score','—')}</p><p>{html.escape(str(hybrid.get('error') or ''))}</p>{('<a href="'+html.escape(Path(hybrid['preview']).relative_to(report_dir).as_posix())+'">פתיחת Overlay</a>') if hybrid.get('preview') and Path(hybrid['preview']).is_file() else ''} {('<br><a href="'+html.escape(Path(hybrid['contact_sheet']).relative_to(report_dir).as_posix())+'">פתיחת חיתוכי שורות</a>') if hybrid.get('contact_sheet') and Path(hybrid['contact_sheet']).is_file() else ''}</div>
<div class="card"><h3>בחירה אוטומטית</h3><p><b>{html.escape(str(selection.get('selected_engine') or 'אין'))}</b></p><p>{html.escape(str(selection.get('reason') or ''))}</p><p class="muted">{html.escape(str(selection.get('warning') or ''))}</p></div>
<div class="card"><h3>Tesseract עברית</h3>{status_badge(tess)}<p>גרסה: {html.escape(str(tess.get('version','—')))}</p><p>שורות: {tess.get('line_count','—')}</p></div>
<div class="card"><h3>HeOCR 0.4.22 — סביבת Windows</h3>{status_badge(heocr)}<p>{html.escape(str(heocr.get('reason') or heocr.get('note') or ''))}</p><p>גרסה: {html.escape(str(heocr.get('version','—')))} · חיתוכים שסופקו: {heocr.get('line_count_supplied','—')} · קריאות שורה מוצלחות: {heocr.get('line_read_success_count','—')}</p></div>
<div class="card"><h3>Kraken / R4d + A1 + R3h</h3>{status_badge(r4d)}<p>{html.escape(str(r4d.get('reason') or r4d.get('note') or ''))}</p><p>שורות: {r4d.get('line_count','—')}</p><p>{html.escape(str(r4d.get('recognition_scope_warning') or ''))}</p></div></div>
<section><h2>סביבת הרצה</h2><pre>{json_pre(inventory)}</pre></section>
<section><h2>תוצאות חלוקה מקומית — מנוע בסיס</h2><pre>{json_pre(local)}</pre></section>
<section><h2>תוצאות מנוע החלוקה המשולב</h2><pre>{json_pre(hybrid)}</pre></section>
<section><h2>החלטת הנתב האוטומטי</h2><pre>{json_pre(selection)}</pre></section>
<section><h2>תוצאות OCR</h2><h3>Tesseract</h3><pre>{json_pre(tess)}</pre><h3>HeOCR</h3><pre>{json_pre(heocr)}</pre></section>
<section><h2>R4d</h2><pre>{json_pre(r4d)}</pre></section>
<section><h2>הערת שימוש</h2><p>הדוח נועד לאבחון סביבת המעבדה ולשמירת תוצאות הרצה. אין להשתמש בתוצאה שנבחרה כטקסט מאומת. יש לתקן ולסמן ידנית מספר עמודים לפני חישוב מדדי דיוק.</p></section></main></html>"""
    path=report_dir/'report.html'; path.write_text(body, encoding='utf-8')
    return path


def run_all(image_path: Path) -> int:
    image_path = image_path.expanduser().resolve()
    if not image_path.is_file():
        print(f'קובץ התמונה לא נמצא: {image_path}', file=sys.stderr); return 2
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    (RESULTS/stamp).mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    inventory = env_inventory()
    try:
        sample = ensure_sample_dataset(image_path)
    except Exception as exc:
        print(f'לא ניתן לרשום את התמונה במאגר המקומי: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    outcomes = []
    try: local = run_local_segmentation(sample, stamp)
    except Exception as exc: local = {'status':'error','reason':str(exc),'traceback':traceback.format_exc()}
    try: hybrid = run_hybrid_segmentation(sample, stamp)
    except Exception as exc: hybrid = {'status':'error','reason':str(exc),'traceback':traceback.format_exc()}
    selection = select_segmentation(local, hybrid)
    (RESULTS/stamp/'automatic_selection.json').write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding='utf-8')
    try: tess = run_tesseract(sample, hybrid, stamp)
    except Exception as exc: tess = {'status':'error','reason':str(exc),'traceback':traceback.format_exc()}
    # Separate engines are opt-in only in the sense of installation; the test run discovers them automatically.
    # Run R4d first; if it succeeds, feed its polygons to HeOCR so the same
    # page can be recognized from R4d crops as well as Kitav's local crops.
    r4d = run_worker('r4d', sample, stamp)
    r4d_geometry = (RESULTS / stamp / 'r4d' / 'geometry.json')
    heocr = run_worker('heocr', sample, stamp, r4d_geometry=r4d_geometry if r4d_geometry.is_file() else None)
    report = make_report(stamp, inventory, sample, local, hybrid, selection, tess, heocr, r4d)
    latest = RESULTS/'latest.txt'; latest.write_text(str(report.relative_to(ROOT)), encoding='utf-8')
    summary = {'report': str(report), 'sample_sha256': sha256(Path(sample['image'])),
               'local_lines': local.get('line_count'), 'hybrid_lines': hybrid.get('line_count'), 'hybrid_score': hybrid.get('diagnostics',{}).get('page_structural_score'), 'selected_engine': selection.get('selected_engine'), 'tesseract_status': tess.get('status'),
               'heocr_status': heocr.get('status'), 'r4d_status': r4d.get('status')}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if local.get('status') == 'success' and hybrid.get('status') == 'success' else 1


def doctor() -> int:
    inv = env_inventory()
    print(json.dumps(inv, ensure_ascii=False, indent=2))
    return 0 if inv['modules'].get('PIL') and inv['modules'].get('numpy') and inv['modules'].get('cv2') else 1

if __name__ == '__main__':
    ap=argparse.ArgumentParser(description='Kitav offline OCR research lab')
    ap.add_argument('command', nargs='?', choices=['doctor','run'], default='doctor')
    ap.add_argument('--image', type=Path, help='תמונה מקומית לבדיקה; אינה נשלחת החוצה')
    args=ap.parse_args()
    if args.command == 'doctor':
        raise SystemExit(doctor())
    if args.image is None:
        ap.error('הפקודה run דורשת --image PATH')
    raise SystemExit(run_all(args.image))
