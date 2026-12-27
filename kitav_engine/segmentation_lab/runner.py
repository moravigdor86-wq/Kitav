# -*- coding: utf-8 -*-
"""Reproducible execution and reporting for segmentation benchmark runs."""
from __future__ import annotations

import csv
import html
import json
import platform
import time
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from .core import evaluate_page, normalize_polygon, polygon_bbox, validate_annotation
from .io import _safe_id, dataset_source_fingerprint, load_dataset, load_sample, sha256_file, write_json


def _version(project_root: Path) -> str:
    path = project_root / "VERSION.txt"
    return path.read_text(encoding="utf-8").strip() if path.exists() else "unknown"


def run_current_local(workspace: Path, project_root: Path, dataset_id: str,
                      run_id: str, split: str = "all") -> dict[str, Any]:
    """Run Kitav's existing local segmentation adapter; no OCR reader is called."""
    import sys
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    try:
        from handwriting_page import segment_handwritten_page
    except Exception as exc:
        raise RuntimeError(f"לא ניתן לטעון את מנוע החלוקה של Kitav: {exc}") from exc

    _safe_id(run_id, "מזהה הרצה")
    dataset_dir, manifest = load_dataset(workspace, dataset_id)
    selected_items = [item for item in manifest.get("items", [])
                      if split == "all" or item.get("split") == split]
    if not selected_items:
        raise ValueError(f"לא נמצאו דוגמאות בחלוקה {split} במאגר {dataset_id}")
    run_dir = workspace / "runs" / run_id
    if run_dir.exists():
        raise FileExistsError(f"הרצה {run_id} כבר קיימת. בחר מזהה חדש כדי לא לדרוס תוצאה קודמת.")
    run_dir.mkdir(parents=True, exist_ok=False)
    prediction_file = run_dir / "predictions.jsonl"
    started_at = datetime.now(timezone.utc).isoformat()
    total = 0
    errors = []
    with prediction_file.open("w", encoding="utf-8") as stream:
        for item in selected_items:
            total += 1
            record: dict[str, Any] = {"sample_id": item["id"], "engine": "kitav_local_v5", "predictions": []}
            try:
                image_path = (dataset_dir / item["image"]).resolve()
                if dataset_dir.resolve() not in image_path.parents:
                    raise ValueError("נתיב תמונה מחוץ למאגר")
                current_image_digest = sha256_file(image_path)
                if item.get("sha256") and current_image_digest != item["sha256"]:
                    raise ValueError("תמונת המקור השתנתה מאז רישום המאגר")
                with Image.open(image_path) as opened:
                    source = ImageOps.exif_transpose(opened).convert("RGB")
                    entries, diagnostics = segment_handwritten_page(source)
                    predictions = []
                    for index, entry in enumerate(entries):
                        bbox = [float(v) for v in entry["bbox"]]
                        predictions.append({
                            "id": f"pred_{index + 1:04d}",
                            "polygon": [[bbox[0], bbox[1]], [bbox[2], bbox[1]],
                                        [bbox[2], bbox[3]], [bbox[0], bbox[3]]],
                            "bbox": bbox,
                            "column": entry.get("column", "full"),
                            "reading_order": index,
                        })
                    preview_rel = f"previews/{item['id']}.png"
                    preview_path = run_dir / preview_rel
                    _draw_prediction_preview(source, predictions, preview_path)
                    record.update({"image_sha256": current_image_digest,
                                   "image_width": source.width, "image_height": source.height,
                                   "diagnostics": diagnostics, "predictions": predictions,
                                   "preview": preview_rel})
            except Exception as exc:
                record["error"] = str(exc)
                errors.append({"sample_id": item["id"], "error": str(exc)})
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    run_info = {
        "schema_version": "1.0", "run_id": run_id,
        "dataset_id": dataset_id, "dataset_name": manifest.get("name"),
        "engine_id": "kitav_local_v5", "engine_label": "Kitav – מנוע חלוקה מקומי קיים",
        "project_version": _version(project_root),
        "lab_version": "0.3.0", "split": split,
        "started_at_utc": started_at,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "python": platform.python_version(),
        "dataset_manifest_sha256": sha256_file(dataset_dir / "manifest.json"),
        "dataset_source_fingerprint": dataset_source_fingerprint(manifest),
        "samples_attempted": total, "samples_with_errors": len(errors),
        "prediction_file": "predictions.jsonl", "errors": errors,
        "scope_warning": "חלוקה בלבד; לא הופעל מנוע פענוח OCR.",
    }
    write_json(run_dir / "run.json", run_info)
    return {"run_dir": str(run_dir), "samples_attempted": total,
            "samples_with_errors": len(errors), "prediction_file": str(prediction_file),
            "run_info": run_info}




def run_hybrid_local(workspace: Path, project_root: Path, dataset_id: str,
                     run_id: str, split: str = "all") -> dict[str, Any]:
    """Run Kitav's multi-view hybrid segmenter and save line crops/diagnostics."""
    import sys
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    try:
        from segmentation_lab.hybrid import segment_page_hybrid
    except Exception as exc:
        raise RuntimeError(f"לא ניתן לטעון את מנוע החלוקה המשולב: {exc}") from exc
    _safe_id(run_id, "מזהה הרצה")
    dataset_dir, manifest = load_dataset(workspace, dataset_id)
    selected_items = [item for item in manifest.get("items", [])
                      if split == "all" or item.get("split") == split]
    if not selected_items:
        raise ValueError(f"לא נמצאו דוגמאות בחלוקה {split} במאגר {dataset_id}")
    run_dir = workspace / "runs" / run_id
    if run_dir.exists():
        raise FileExistsError(f"הרצה {run_id} כבר קיימת. בחר מזהה חדש כדי לא לדרוס תוצאה קודמת.")
    run_dir.mkdir(parents=True, exist_ok=False)
    crop_root = run_dir / "line_crops"
    crop_root.mkdir()
    prediction_file = run_dir / "predictions.jsonl"
    started_at = datetime.now(timezone.utc).isoformat()
    errors = []
    total = 0
    with prediction_file.open("w", encoding="utf-8") as stream:
        for item in selected_items:
            total += 1
            record: dict[str, Any] = {"sample_id": item["id"], "engine": "kitav_hybrid_multiview_curved_v2", "predictions": []}
            try:
                image_path = (dataset_dir / item["image"]).resolve()
                if dataset_dir.resolve() not in image_path.parents:
                    raise ValueError("נתיב תמונה מחוץ למאגר")
                digest = sha256_file(image_path)
                if item.get("sha256") and digest != item["sha256"]:
                    raise ValueError("תמונת המקור השתנתה מאז רישום המאגר")
                with Image.open(image_path) as opened:
                    source = ImageOps.exif_transpose(opened).convert("RGB")
                    entries, diagnostics = segment_page_hybrid(source)
                predictions = []
                for index, entry in enumerate(entries):
                    crop_name = f"line_{index+1:03d}.png"
                    entry["crop"].save(crop_root / crop_name)
                    predictions.append({
                        "id": entry["id"], "polygon": entry["polygon"],
                        "bbox": entry["bbox"], "column": entry.get("column", "full"),
                        "reading_order": index, "center_y": entry.get("center_y"),
                        "confidence_score": entry.get("confidence_score"),
                        "review_required": entry.get("review_required", False),
                        "review_reasons": entry.get("review_reasons", []),
                        "supporting_views": entry.get("supporting_views", []),
                        "line_center_path": entry.get("line_center_path", []),
                        "geometry_refinement": entry.get("geometry_refinement", {}),
                        "geometry_notes": entry.get("geometry_notes", []),
                        "crop": f"line_crops/{crop_name}",
                    })
                preview_rel = f"previews/{item['id']}.png"
                _draw_hybrid_preview(source, entries, run_dir / preview_rel)
                record.update({"image_sha256": digest, "image_width": source.width,
                               "image_height": source.height, "diagnostics": diagnostics,
                               "predictions": predictions, "preview": preview_rel})
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                errors.append({"sample_id": item["id"], "error": record["error"]})
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    run_info = {
        "schema_version": "1.0", "run_id": run_id,
        "dataset_id": dataset_id, "dataset_name": manifest.get("name"),
        "engine_id": "kitav_hybrid_multiview_curved_v2",
        "engine_label": "Kitav Hybrid – הסכמה רב-תצוגתית, קווי מסלול ומעטפות שורה מעוקלות",
        "project_version": _version(project_root), "lab_version": "0.3.0",
        "split": split, "started_at_utc": started_at,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "python": platform.python_version(),
        "dataset_manifest_sha256": sha256_file(dataset_dir / "manifest.json"),
        "dataset_source_fingerprint": dataset_source_fingerprint(manifest),
        "samples_attempted": total, "samples_with_errors": len(errors),
        "prediction_file": "predictions.jsonl", "errors": errors,
        "scope_warning": "חלוקה בלבד. confidence הוא ציון הסכמה מבנית בין תצוגות, לא הסתברות לדיוק. קווי המסלול הם אומדן גאומטרי ולא topline/baseline מאומת.",
    }
    write_json(run_dir / "run.json", run_info)
    return {"run_dir": str(run_dir), "samples_attempted": total,
            "samples_with_errors": len(errors), "prediction_file": str(prediction_file),
            "run_info": run_info}


def _draw_hybrid_preview(image: Image.Image, entries: list[dict[str, Any]], out_path: Path) -> None:
    im = image.convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for index, item in enumerate(entries):
        points = [(round(float(x)), round(float(y))) for x, y in item["polygon"]]
        review = item.get("review_required", False)
        color = (235, 145, 15, 235) if review else (25, 155, 75, 235)
        draw.polygon(points, outline=color, width=2)
        x0, y0 = item["bbox"][:2]
        draw.text((int(x0), int(y0)), f"H{index+1}", fill=(0, 80, 35, 255),
                  stroke_width=1, stroke_fill=(255, 255, 255, 220))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(im, layer).convert("RGB").save(out_path, format="PNG", optimize=True)


def run_kraken_r4d(workspace: Path, dataset_id: str, run_id: str,
                   model_path: Path, split: str = "all",
                   text_direction: str = "horizontal-rl",
                   allow_unverified_kraken: bool = False) -> dict[str, Any]:
    """Run the optional Hebrew R4d segmenter and register its geometry.

    This is deliberately segmentation-only: A1 reading order and R3h OCR are
    not invoked. It uses the same external-prediction contract and evaluator
    as every other engine in the lab.
    """
    from .r4d import load_r4d_model, predict_page, segmentation_to_record

    _safe_id(run_id, "מזהה הרצה")
    _safe_id(dataset_id, "מזהה מאגר")
    dataset_dir, manifest = load_dataset(workspace, dataset_id)
    selected_items = [item for item in manifest.get("items", [])
                      if split == "all" or item.get("split") == split]
    if not selected_items:
        raise ValueError(f"לא נמצאו דוגמאות בחלוקה {split} במאגר {dataset_id}")
    if (workspace / "runs" / run_id).exists():
        raise FileExistsError(f"הרצה {run_id} כבר קיימת. בחר מזהה חדש כדי לא לדרוס תוצאה קודמת.")

    # Validate model checksum and runtime before reading any dataset image.
    model, config_class, kraken_version, model_info = load_r4d_model(
        model_path, allow_unverified_kraken=allow_unverified_kraken)
    model_info_for_record = {key: value for key, value in model_info.items() if key != "path"}

    records: list[dict[str, Any]] = []
    for item in selected_items:
        image_path = (dataset_dir / item["image"]).resolve()
        if dataset_dir.resolve() not in image_path.parents:
            raise ValueError(f"נתיב תמונה מחוץ למאגר: {item['id']}")
        digest = sha256_file(image_path)
        if item.get("sha256") and digest != item["sha256"]:
            raise ValueError(f"תמונת המקור השתנתה מאז רישום המאגר: {item['id']}")
        with Image.open(image_path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        segmentation = predict_page(model, config_class, image, text_direction=text_direction)
        record = segmentation_to_record(
            segmentation, item["id"], digest, image.size,
            model_info_for_record, kraken_version, text_direction)
        records.append(record)

    # Reuse the central validator/importer so all engines obey the same
    # image-hash, dimensions, polygon, and duplicate-sample checks.
    with tempfile.TemporaryDirectory(prefix="kitav_r4d_") as temp_dir:
        predictions_path = Path(temp_dir) / "predictions.jsonl"
        with predictions_path.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        result = import_external_predictions(
            workspace, dataset_id, run_id, predictions_path,
            engine_id="heocr_r4d", engine_label="HeOCR R4d – חלוקת שורות בעברית")

    run_dir = Path(result["run_dir"])
    run_info_path = run_dir / "run.json"
    run_info = json.loads(run_info_path.read_text(encoding="utf-8"))
    run_info.update({
        "split": split,
        "engine_version": "R4d model version " + "10.5281/zenodo.24372337",
        "model": {
            "name": "HeOCR R4d",
            "version_doi": "10.5281/zenodo.24372337",
            "filename": model_info_for_record["filename"],
            "sha256": model_info_for_record["sha256"],
            "size_bytes": model_info_for_record["size_bytes"],
            "license": "Apache-2.0",
        },
        "kraken_version": kraken_version,
        "kraken_version_matches_model_reference": kraken_version == "7.0.2",
        "allow_unverified_kraken_version": bool(allow_unverified_kraken),
        "text_direction": text_direction,
        "recognition_executed": False,
        "reading_order_model_executed": False,
        "baseline_metric_note": "R4d baseline points are retained as native metadata only until their Hebrew topline convention is independently verified.",
        "model_evaluation_note": "R4d has no reviewed held-out evaluation on real scans; this run is an empirical local test, not a production accuracy claim.",
    })
    write_json(run_info_path, run_info)
    result["run_info"] = run_info
    return result

def _read_predictions(path: Path) -> dict[str, dict[str, Any]]:
    result = {}
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = record.get("sample_id")
            if not key:
                raise ValueError(f"שורת תחזית {line_no}: חסר sample_id")
            if key in result:
                raise ValueError(f"sample_id כפול בקובץ התחזיות: {key}")
            result[key] = record
    return result


def _draw_prediction_preview(image: Image.Image, predictions: list[dict[str, Any]], out_path: Path) -> None:
    im = image.convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for index, item in enumerate(predictions):
        poly = normalize_polygon(item)
        points = [(round(x), round(y)) for x, y in poly]
        draw.polygon(points, outline=(220, 35, 35, 235), width=3)
        x0, y0, _, _ = polygon_bbox(poly)
        draw.text((round(x0), round(y0)), f"P{index + 1}", fill=(170, 0, 0, 255),
                  stroke_width=1, stroke_fill=(255, 255, 255, 220))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(im, layer).convert("RGB").save(out_path, format="PNG", optimize=True)


def _draw_overlay(image_path: Path, gt_lines: list[dict[str, Any]],
                  pred_lines: list[dict[str, Any]], metrics: dict[str, Any], out_path: Path) -> None:
    with Image.open(image_path) as opened:
        im = ImageOps.exif_transpose(opened).convert("RGBA")
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    matches = {m["prediction_index"]: m["ground_truth_index"] for m in metrics.get("matches", [])}
    for i, line in enumerate(gt_lines):
        try:
            poly = normalize_polygon(line)
            points = [(round(x), round(y)) for x, y in poly]
            draw.polygon(points, outline=(25, 180, 70, 230), width=3)
            x0, y0, _, _ = polygon_bbox(poly)
            draw.text((round(x0), round(y0)), f"G{i+1}", fill=(0, 120, 35, 255), stroke_width=1, stroke_fill=(255,255,255,220))
        except Exception:
            continue
    for i, line in enumerate(pred_lines):
        try:
            poly = normalize_polygon(line)
            points = [(round(x), round(y)) for x, y in poly]
            color = (250, 175, 0, 235) if i in matches else (230, 35, 35, 230)
            draw.polygon(points, outline=color, width=3)
            x0, y0, _, _ = polygon_bbox(poly)
            draw.text((round(x0), round(y0) + 13), f"P{i+1}", fill=(160, 0, 0, 255), stroke_width=1, stroke_fill=(255,255,255,220))
        except Exception:
            continue
    combined = Image.alpha_composite(im, overlay).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.save(out_path, format="PNG", optimize=True)


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(int(r["metrics"]["true_positives_iou50"]) for r in rows)
    fp = sum(int(r["metrics"]["false_positives_iou50"]) for r in rows)
    fn = sum(int(r["metrics"]["false_negatives_iou50"]) for r in rows)
    precision = tp / (tp + fp) if tp + fp else (1.0 if not fn else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    tp75 = sum(int(r["metrics"]["true_positives_iou75"]) for r in rows)
    total_gt = sum(int(r["metrics"]["ground_truth_lines"]) for r in rows)
    total_pred = sum(int(r["metrics"]["predicted_lines"]) for r in rows)
    f175 = 2 * tp75 / (total_gt + total_pred) if total_gt + total_pred else 1.0
    return {
        "pages_evaluated": len(rows), "ground_truth_lines": total_gt,
        "predicted_lines": total_pred, "tp_iou50": tp, "fp_iou50": fp, "fn_iou50": fn,
        "precision_iou50": round(precision, 6), "recall_iou50": round(recall, 6),
        "f1_iou50": round(f1, 6), "f1_iou75": round(f175, 6),
        "split_events": sum(r["metrics"]["split_count"] for r in rows),
        "merge_events": sum(r["metrics"]["merge_count"] for r in rows),
        "macro_f1_iou50": round(sum(r["metrics"]["f1_iou50"] for r in rows) / len(rows), 6) if rows else 0.0,
    }


def _write_html_report(path: Path, report: dict[str, Any]) -> None:
    overall = report["overall"]
    rows = []
    for item in report["pages"]:
        m = item["metrics"]
        overlay_href = f"../../runs/{html.escape(report['run_id'])}/{html.escape(item.get('overlay', ''))}"
        rows.append(
            "<tr><td>{}</td><td>{}/{}</td><td>{:.3f}</td><td>{}</td><td>{}</td><td>{}</td><td><a href=\"{}\">פתח</a></td></tr>".format(
                html.escape(item["sample_id"]), m["predicted_lines"], m["ground_truth_lines"],
                m["f1_iou50"], m["split_count"], m["merge_count"],
                html.escape(item.get("split", "")), overlay_href))
    body = f"""<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>דוח מעבדת חלוקת שורות</title><style>
body{{font-family:Arial, sans-serif;background:#f4f6f8;color:#172033;margin:24px;line-height:1.6}}
main{{max-width:1100px;margin:auto}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}}
.card,section{{background:white;border:1px solid #dce3eb;border-radius:12px;padding:16px;margin:12px 0}}
.big{{font-size:28px;font-weight:700}}table{{width:100%;border-collapse:collapse;background:white}}th,td{{padding:10px;border-bottom:1px solid #e3e8ee;text-align:right}}th{{background:#eef2f7}}
.note{{color:#555}}code{{direction:ltr;unicode-bidi:embed}}
</style><main><h1>דוח הערכת חלוקת שורות</h1>
<p>מאגר: <b>{html.escape(report['dataset_name'])}</b> · הרצה: <code>{html.escape(report['run_id'])}</code></p>
<p class="note">המדדים מעריכים חלוקת שורות בלבד. הם אינם מודדים דיוק פענוח אותיות או OCR.</p>
<div class="cards"><div class="card">F1 IoU 0.50<div class="big">{overall['f1_iou50']:.3f}</div></div>
<div class="card">Precision<div class="big">{overall['precision_iou50']:.3f}</div></div>
<div class="card">Recall<div class="big">{overall['recall_iou50']:.3f}</div></div>
<div class="card">F1 IoU 0.75<div class="big">{overall['f1_iou75']:.3f}</div></div>
<div class="card">פיצולים<div class="big">{overall['split_events']}</div></div>
<div class="card">איחודים<div class="big">{overall['merge_events']}</div></div></div>
<section><h2>תוצאות לפי עמוד</h2><table><thead><tr><th>עמוד</th><th>שורות זוהו / אמת</th><th>F1</th><th>פיצולים</th><th>איחודים</th><th>חלוקה</th><th>תצוגה</th></tr></thead><tbody>{''.join(rows)}</tbody></table></section>
<p class="note">התאמת שורה נעשית בהתאמה חד-חד-ערכית מרבית לפי IoU של מצולעי השורות. ספי ההתאמה: 0.50 ו־0.75. אירועי פיצול/איחוד הם סימני אבחון המבוססים על חפיפה של 20% ומעלה, ויש לבחון אותם חזותית.</p>
</main></html>"""
    path.write_text(body, encoding="utf-8")


def evaluate_run(workspace: Path, dataset_id: str, run_id: str, split: str = "test") -> dict[str, Any]:
    _safe_id(run_id, "מזהה הרצה")
    dataset_dir, manifest = load_dataset(workspace, dataset_id)
    run_dir = workspace / "runs" / run_id
    run_info_path = run_dir / "run.json"
    if not run_info_path.exists():
        raise FileNotFoundError(f"לא נמצאו פרטי הרצה: {run_info_path}")
    run_info = json.loads(run_info_path.read_text(encoding="utf-8"))
    if run_info.get("dataset_id") != dataset_id:
        raise ValueError("ההרצה שייכת למאגר אחר; לא ניתן להעריך אותה מול המאגר המבוקש")
    recorded_source_fingerprint = run_info.get("dataset_source_fingerprint")
    if recorded_source_fingerprint:
        current_fingerprint = dataset_source_fingerprint(manifest)
        if recorded_source_fingerprint != current_fingerprint:
            raise ValueError("תמונות המקור או חלוקת המאגר השתנו מאז ההרצה. כדי לשמור על השוואה הוגנת, יש להריץ מחדש את המנוע.")
    else:
        # Compatibility for older runs written before source fingerprints existed.
        recorded_manifest_hash = run_info.get("dataset_manifest_sha256")
        current_manifest_hash = sha256_file(dataset_dir / "manifest.json")
        if recorded_manifest_hash and recorded_manifest_hash != current_manifest_hash:
            raise ValueError("קובץ המאגר השתנה מאז ההרצה. כדי לשמור על השוואה הוגנת, יש להריץ מחדש את המנוע על המאגר הנוכחי.")
    predictions = _read_predictions(run_dir / run_info.get("prediction_file", "predictions.jsonl"))
    unknown_ids = sorted(set(predictions) - {item["id"] for item in manifest.get("items", [])})
    if unknown_ids:
        raise ValueError("קובץ התחזיות מכיל דוגמאות שאינן במאגר: " + ", ".join(unknown_ids[:10]))
    report_rows = []
    skipped = []
    for item in manifest.get("items", []):
        if split != "all" and item.get("split") != split:
            continue
        try:
            image_path, annotation = load_sample(dataset_dir, item)
        except Exception as exc:
            skipped.append({"sample_id": item.get("id"), "reason": str(exc)})
            continue
        status = annotation.get("annotation_status")
        if status != "ground_truth":
            skipped.append({"sample_id": item.get("id"), "reason": f"annotation_status={status}; לא נכלל במדדי אמת"})
            continue
        with Image.open(image_path) as opened:
            image = ImageOps.exif_transpose(opened)
            width, height = image.size
        validation = validate_annotation(annotation, width, height)
        if validation:
            skipped.append({"sample_id": item.get("id"), "reason": "; ".join(validation)})
            continue
        digest = sha256_file(image_path)
        if annotation.get("image", {}).get("sha256") and annotation["image"]["sha256"] != digest:
            skipped.append({"sample_id": item.get("id"), "reason": "SHA-256 של תמונת המקור השתנה מאז הסימון"})
            continue
        pred_record = predictions.get(item["id"], {})
        if pred_record.get("error"):
            skipped.append({"sample_id": item["id"], "reason": f"כשל בהרצה: {pred_record['error']}"})
            continue
        if pred_record.get("image_sha256") and pred_record["image_sha256"] != digest:
            skipped.append({"sample_id": item["id"], "reason": "תמונת התחזית שונה מתמונת המקור הנוכחית"})
            continue
        gt_lines = annotation.get("lines", [])
        pred_lines = pred_record.get("predictions", [])
        metrics = evaluate_page(gt_lines, pred_lines)
        overlay_rel = f"overlays/{item['id']}.png"
        _draw_overlay(image_path, gt_lines, pred_lines, metrics, run_dir / overlay_rel)
        report_rows.append({"sample_id": item["id"], "split": item.get("split"),
                            "metrics": metrics, "overlay": overlay_rel,
                            "diagnostics": pred_record.get("diagnostics", {})})

    if not report_rows:
        reason = "לא נמצאו דפים מסומנים ותקינים בחלוקה שנבחרה. אין להחליף בשקט ל-all; יש לייבא סימוני אמת או לבחור --split all במפורש."
        raise ValueError(reason + f" (split={split}, skipped={len(skipped)})")
    report = {
        "schema_version": "1.0", "dataset_id": dataset_id,
        "dataset_name": manifest.get("name", dataset_id), "run_id": run_id,
        "engine_id": run_info.get("engine_id"), "engine_label": run_info.get("engine_label"),
        "split_evaluated": split, "metric_definition": {
            "line_match": "maximum one-to-one polygon IoU assignment",
            "thresholds": [0.5, 0.75],
            "split_merge_overlap_fraction": 0.20,
            "scope": "line segmentation only; not OCR accuracy"},
        "overall": _aggregate(report_rows), "pages": report_rows,
        "skipped": skipped, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "warnings": (([] if split in {"test", "train"} else ["המדד אינו מוגבל לחלוקת test רשמית."])
                     + (["מספר העמודים קטן מ-10; יש להתייחס לתוצאה כממצא ראשוני ולא כמסקנה כללית."]
                        if len(report_rows) < 10 else [])),
    }
    report_dir = workspace / "reports" / run_id
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / "report.json", report)
    with (report_dir / "pages.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "split", "ground_truth_lines", "predicted_lines",
                                                "precision_iou50", "recall_iou50", "f1_iou50", "f1_iou75",
                                                "split_count", "merge_count", "overlay"])
        writer.writeheader()
        for row in report_rows:
            m = row["metrics"]
            writer.writerow({"sample_id": row["sample_id"], "split": row["split"],
                             "ground_truth_lines": m["ground_truth_lines"], "predicted_lines": m["predicted_lines"],
                             "precision_iou50": m["precision_iou50"], "recall_iou50": m["recall_iou50"],
                             "f1_iou50": m["f1_iou50"], "f1_iou75": m["f1_iou75"],
                             "split_count": m["split_count"], "merge_count": m["merge_count"],
                             "overlay": f"../../runs/{run_id}/{row['overlay']}"})
    _write_html_report(report_dir / "report.html", report)
    write_json(run_dir / "evaluation.json", report)
    return {"report_dir": str(report_dir), "report": report}


def import_external_predictions(workspace: Path, dataset_id: str, run_id: str,
                                predictions_path: Path, engine_id: str,
                                engine_label: str = "External segmentation engine") -> dict[str, Any]:
    """Register a standard JSONL prediction file from another segmentation engine."""
    _safe_id(run_id, "מזהה הרצה")
    _safe_id(engine_id, "מזהה מנוע")
    dataset_dir, manifest = load_dataset(workspace, dataset_id)
    run_dir = workspace / "runs" / run_id
    if run_dir.exists():
        raise FileExistsError(f"הרצה {run_id} כבר קיימת. בחר מזהה חדש כדי לא לדרוס תוצאה קודמת.")
    known = {item["id"]: item for item in manifest.get("items", [])}
    output_records = []
    seen = set()
    errors = []
    with predictions_path.open("r", encoding="utf-8-sig") as stream:
        for line_no, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
                sample_id = record.get("sample_id")
                if sample_id not in known:
                    raise ValueError(f"sample_id לא נמצא במאגר: {sample_id}")
                if sample_id in seen:
                    raise ValueError(f"sample_id מופיע יותר מפעם אחת: {sample_id}")
                seen.add(sample_id)
                image_path = (dataset_dir / known[sample_id]["image"]).resolve()
                if dataset_dir.resolve() not in image_path.parents:
                    raise ValueError("נתיב תמונה יוצא מתיקיית המאגר")
                current_image_digest = sha256_file(image_path)
                if known[sample_id].get("sha256") and current_image_digest != known[sample_id]["sha256"]:
                    raise ValueError("תמונת המקור השתנתה מאז רישום המאגר")
                supplied_image_digest = record.get("image_sha256")
                if supplied_image_digest and supplied_image_digest.lower() != current_image_digest:
                    raise ValueError("תחזיות המנוע נוצרו מתמונת מקור אחרת (SHA-256 אינו תואם)")
                with Image.open(image_path) as opened:
                    source_image = ImageOps.exif_transpose(opened)
                    image_width, image_height = source_image.size
                supplied_width, supplied_height = record.get("image_width"), record.get("image_height")
                if supplied_width is not None and int(supplied_width) != image_width:
                    raise ValueError("רוחב התמונה בתחזית אינו תואם לתמונת המקור")
                if supplied_height is not None and int(supplied_height) != image_height:
                    raise ValueError("גובה התמונה בתחזית אינו תואם לתמונת המקור")
                raw_predictions = record.get("predictions", [])
                if not isinstance(raw_predictions, list):
                    raise ValueError("predictions חייב להיות מערך")
                normalized = []
                for index, pred in enumerate(raw_predictions):
                    if not isinstance(pred, dict):
                        raise ValueError(f"תחזית {index+1} חייבת להיות אובייקט")
                    polygon = normalize_polygon(pred)
                    if any(x < -2 or y < -2 or x > image_width + 2 or y > image_height + 2 for x, y in polygon):
                        raise ValueError(f"תחזית {index+1}: polygon מחוץ לגבולות תמונת המקור")
                    normalized_pred = {"id": str(pred.get("id") or f"pred_{index+1:04d}"),
                                       "polygon": polygon,
                                       "reading_order": pred.get("reading_order", index)}
                    if pred.get("baseline") is not None:
                        baseline = pred["baseline"]
                        if not isinstance(baseline, list) or len(baseline) < 2:
                            raise ValueError(f"תחזית {index+1}: baseline חייב לכלול לפחות 2 נקודות")
                        normalized_baseline = []
                        for point in baseline:
                            if not isinstance(point, (list, tuple)) or len(point) < 2:
                                raise ValueError(f"תחזית {index+1}: נקודת baseline לא תקינה")
                            x, y = float(point[0]), float(point[1])
                            if not (0 <= x <= image_width and 0 <= y <= image_height):
                                raise ValueError(f"תחזית {index+1}: baseline מחוץ לגבולות התמונה")
                            normalized_baseline.append([x, y])
                        normalized_pred["baseline"] = normalized_baseline
                    normalized.append(normalized_pred)
                output_records.append({"sample_id": sample_id, "engine": engine_id,
                                       "image_sha256": current_image_digest,
                                       "image_width": image_width, "image_height": image_height,
                                       "source_integrity_verified": bool(supplied_image_digest),
                                       "predictions": normalized,
                                       "diagnostics": record.get("diagnostics", {}),
                                       "source_record": record.get("source_record")})
            except Exception as exc:
                errors.append({"line": line_no, "error": str(exc)})
    if errors:
        raise ValueError("קובץ התחזיות לא יובא; נמצאו שגיאות: " + json.dumps(errors, ensure_ascii=False))
    if not output_records:
        raise ValueError("קובץ התחזיות ריק")
    run_dir.mkdir(parents=True, exist_ok=False)
    output_file = run_dir / "predictions.jsonl"
    with output_file.open("w", encoding="utf-8") as stream:
        for record in output_records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    run_info = {
        "schema_version": "1.0", "run_id": run_id, "dataset_id": dataset_id,
        "dataset_name": manifest.get("name"), "engine_id": engine_id,
        "engine_label": engine_label, "project_version": "external",
        "lab_version": "0.3.0", "split": "as_provided",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "python": platform.python_version(),
        "dataset_manifest_sha256": sha256_file(dataset_dir / "manifest.json"),
        "dataset_source_fingerprint": dataset_source_fingerprint(manifest),
        "samples_attempted": len(output_records), "samples_with_errors": 0,
        "prediction_file": "predictions.jsonl",
        "scope_warning": "תחזיות חיצוניות; הערכה תתבצע רק מול סימוני אמת תקינים.",
        "unverified_external_source_records": sum(1 for record in output_records if not record["source_integrity_verified"]),
    }
    write_json(run_dir / "run.json", run_info)
    return {"run_dir": str(run_dir), "samples_imported": len(output_records),
            "prediction_file": str(output_file), "engine_id": engine_id}
