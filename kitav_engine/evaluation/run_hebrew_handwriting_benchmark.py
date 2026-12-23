"""Run HeOCR's bundled Hebrew handwriting line reader on the gated ivrit.ai benchmark.

The dataset is downloaded only after the user has accepted its access conditions in
Hugging Face. Images and text remain in the user's local dataset cache and memory.
The output report contains aggregate metrics and sample indices only, never images,
reference text, OCR text, writer demographics, or contributor identifiers.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import html
import io
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from .metrics import character_error_rate, normalize_text, word_error_rate

DEFAULT_DATASET = "ivrit-ai/hebrew-handwriting-ocr-benchmark"
SUPPORTED_CONFIGS = ("lines", "pages")


def _image(value: Any) -> Image.Image:
    """Convert a Hugging Face decoded image value to a detached RGB PIL image."""
    if isinstance(value, Image.Image):
        return value.convert("RGB").copy()
    if isinstance(value, dict):
        raw = value.get("bytes")
        if raw:
            with Image.open(io.BytesIO(raw)) as opened:
                return opened.convert("RGB").copy()
        path = value.get("path")
        if isinstance(path, str) and path:
            with Image.open(path) as opened:
                return opened.convert("RGB").copy()
    raise TypeError("dataset image is not a decoded PIL image or a {bytes,path} image value")


def _line_box_crop(page: Image.Image, line: dict[str, Any]) -> Image.Image:
    """Crop a benchmark page line using its documented x/y/w/h coordinate contract."""
    box = line.get("bbox")
    if not isinstance(box, dict):
        raise ValueError("page benchmark line is missing its bbox object")
    values = []
    for key in ("x", "y", "w", "h"):
        value = box.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"line bbox {key} must be numeric")
        values.append(float(value))
    x, y, width, height = values
    if width <= 0 or height <= 0:
        raise ValueError("line bbox width and height must be positive")
    left, top = max(0, int(x)), max(0, int(y))
    right, bottom = min(page.width, int(x + width)), min(page.height, int(y + height))
    if right <= left or bottom <= top:
        raise ValueError("line bbox does not intersect the page image")
    return page.crop((left, top, right, bottom))


def _examples(rows: Iterable[dict[str, Any]], config: str):
    """Yield line examples and local preparation errors without retaining row metadata."""
    sample_index = 0
    for row in rows:
        if config == "lines":
            text = row.get("text")
            if not isinstance(text, str):
                yield sample_index, 0, None, "", TypeError("benchmark line text is missing")
                sample_index += 1
                continue
            try:
                line_image = _image(row.get("image"))
                yield sample_index, 0, line_image, text, None
            except Exception as exc:
                yield sample_index, 0, None, text, exc
            sample_index += 1
            continue

        lines = row.get("lines")
        if not isinstance(lines, list):
            yield sample_index, 0, None, "", TypeError("benchmark page lines list is missing")
            sample_index += 1
            continue
        try:
            page_image = _image(row.get("image"))
        except Exception as exc:
            for line_index, line in enumerate(lines):
                text = line.get("text", "") if isinstance(line, dict) else ""
                if not isinstance(text, str):
                    text = ""
                yield sample_index, line_index, None, text, exc
                sample_index += 1
            continue

        for line_index, line in enumerate(lines):
            if not isinstance(line, dict) or not isinstance(line.get("text"), str):
                yield sample_index, line_index, None, "", TypeError("page line text is missing")
                sample_index += 1
                continue
            try:
                crop = _line_box_crop(page_image, line)
                yield sample_index, line_index, crop, line["text"], None
            except Exception as exc:
                yield sample_index, line_index, None, line["text"], exc
            sample_index += 1


def word_coverage(reference: str, prediction: str) -> dict[str, Any]:
    """Multiset fraction of reference whitespace-delimited tokens found in the reading."""
    reference_tokens = normalize_text(reference).split()
    prediction_tokens = normalize_text(prediction).split()
    if not reference_tokens:
        return {
            "rate": None,
            "matched_tokens": 0,
            "reference_tokens": 0,
            "defined": False,
        }
    matched = sum((Counter(reference_tokens) & Counter(prediction_tokens)).values())
    return {
        "rate": matched / len(reference_tokens),
        "matched_tokens": matched,
        "reference_tokens": len(reference_tokens),
        "defined": True,
    }


def _micro_summary(items: list[dict[str, Any]], *, nonblank_only: bool) -> dict[str, Any]:
    selected = [
        item for item in items
        if not nonblank_only or item.get("status") == "success"
    ]
    cer_edits = sum(item["cer_edits"] for item in selected)
    cer_units = sum(item["cer_reference_units"] for item in selected)
    wer_edits = sum(item["wer_edits"] for item in selected)
    wer_units = sum(item["wer_reference_units"] for item in selected)
    coverage_matches = sum(item["word_coverage_matches"] for item in selected)
    coverage_units = sum(item["word_coverage_reference_tokens"] for item in selected)
    cer_rates = [item["cer"] for item in selected if item["cer"] is not None]
    wer_rates = [item["wer"] for item in selected if item["wer"] is not None]
    coverage_rates = [
        item["word_coverage"] for item in selected if item["word_coverage"] is not None
    ]
    return {
        "sample_count": len(selected),
        "median_cer": statistics.median(cer_rates) if cer_rates else None,
        "micro_cer": cer_edits / cer_units if cer_units else None,
        "cer_edits": cer_edits,
        "cer_reference_characters": cer_units,
        "median_wer": statistics.median(wer_rates) if wer_rates else None,
        "micro_wer": wer_edits / wer_units if wer_units else None,
        "wer_edits": wer_edits,
        "wer_reference_words": wer_units,
        "median_word_coverage": statistics.median(coverage_rates) if coverage_rates else None,
        "micro_word_coverage": coverage_matches / coverage_units if coverage_units else None,
        "word_coverage_matched_tokens": coverage_matches,
        "word_coverage_reference_tokens": coverage_units,
        "blank_outputs_excluded": nonblank_only,
    }


def evaluate_rows(
    rows: Iterable[dict[str, Any]],
    reader: Any,
    *,
    config: str,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Evaluate line reading only; return metrics without exposing any transcript."""
    if config not in SUPPORTED_CONFIGS:
        raise ValueError(f"config must be one of: {', '.join(SUPPORTED_CONFIGS)}")
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive")

    records: list[dict[str, Any]] = []
    read_errors: Counter[str] = Counter()
    crop_errors: Counter[str] = Counter()
    try:
        examples = _examples(rows, config)
        for sample_index, line_index, line_image, reference_text, preparation_error in examples:
            if max_samples is not None and len(records) >= max_samples:
                break
            if preparation_error is not None:
                prediction = ""
                confidence_value = None
                status = "error"
                crop_errors[type(preparation_error).__name__] += 1
            else:
                try:
                    prediction, confidence = reader.read(line_image)
                    if not isinstance(prediction, str):
                        raise TypeError("line reader returned a non-string prediction")
                    confidence_value = float(confidence)
                    if not 0.0 <= confidence_value <= 1.0:
                        confidence_value = None
                    status = "success" if prediction.strip() else "blank"
                except Exception as exc:
                    prediction = ""
                    confidence_value = None
                    status = "error"
                    read_errors[type(exc).__name__] += 1

            cer = character_error_rate(reference_text, prediction)
            wer = word_error_rate(reference_text, prediction)
            coverage = word_coverage(reference_text, prediction)
            records.append({
                "sample_index": sample_index,
                "line_index": line_index,
                "status": status,
                "cer": cer["rate"],
                "wer": wer["rate"],
                "cer_edits": cer["edits"],
                "cer_reference_units": cer["reference_units"],
                "wer_edits": wer["edits"],
                "wer_reference_units": wer["reference_units"],
                "word_coverage": coverage["rate"],
                "word_coverage_matches": coverage["matched_tokens"],
                "word_coverage_reference_tokens": coverage["reference_tokens"],
                "confidence": confidence_value,
            })
    except Exception as exc:
        crop_errors[type(exc).__name__] += 1

    nonblank = [item for item in records if item["status"] == "success"]
    confidence_values = [
        item["confidence"] for item in records if item["confidence"] is not None
    ]
    return {
        "schema": "kitav.hebrew_handwriting_line_benchmark.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_scope": "line_recognition_on_reference_crops_only",
        "segmentation_evaluated": False,
        "reference_lines_seen": len(records),
        "lines_evaluated": len(records),
        "successful_reads": len(nonblank),
        "blank_outputs": sum(item["status"] == "blank" for item in records),
        "read_errors": sum(read_errors.values()),
        "crop_or_dataset_errors": sum(crop_errors.values()),
        "read_error_types": dict(sorted(read_errors.items())),
        "crop_or_dataset_error_types": dict(sorted(crop_errors.items())),
        "mean_reader_confidence": (
            sum(confidence_values) / len(confidence_values) if confidence_values else None
        ),
        "metrics_including_blank_and_failed_reads": _micro_summary(records, nonblank_only=False),
        "metrics_excluding_blank_and_failed_reads": _micro_summary(records, nonblank_only=True),
        "per_sample": [
            {key: value for key, value in item.items()
             if key not in {"cer_edits", "cer_reference_units", "wer_edits", "wer_reference_units", "word_coverage_matches", "word_coverage_reference_tokens"}}
            for item in records
        ],
        "privacy": (
            "No page images, reference text, OCR text, writer demographics, contributor IDs, "
            "or external record identifiers are written to this report."
        ),
        "interpretation": (
            "CER/WER are error rates, not accuracy percentages. Reader confidence is not calibrated "
            "accuracy. Blank/error outputs are counted in the all-samples metrics and also reported "
            "separately; nonblank-only metrics are supplementary and must not replace all-samples metrics."
        ),
    }


def write_html_report(report: dict[str, Any], output_path: Path) -> None:
    """Write a transcript-free local HTML summary."""
    def percent(value: Any) -> str:
        return "—" if value is None else f"{float(value) * 100:.2f}%"

    rows = []
    for item in report.get("per_sample", []):
        status = {
            "success": "נקראה",
            "blank": "פלט ריק",
            "error": "שגיאה",
        }.get(item.get("status"), str(item.get("status", "לא ידוע")))
        rows.append(
            "<tr>"
            f"<td>{int(item.get('sample_index', 0)) + 1}</td>"
            f"<td>{int(item.get('line_index', 0)) + 1}</td>"
            f"<td>{html.escape(status)}</td>"
            f"<td>{percent(item.get('cer'))}</td>"
            f"<td>{percent(item.get('wer'))}</td>"
            f"<td>{percent(item.get('word_coverage'))}</td>"
            f"<td>{percent(item.get('confidence'))}</td>"
            "</tr>"
        )

    all_metrics = report.get("metrics_including_blank_and_failed_reads", {})
    nonblank_metrics = report.get("metrics_excluding_blank_and_failed_reads", {})
    dataset = report.get("dataset", {})
    model = report.get("model", {})
    model_label = html.escape(str(model.get("model", "")))
    model_licence = html.escape(str(model.get("licence", "לא צוין")))
    body = f"""<!doctype html>
<html lang="he" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>דוח בדיקת כתב יד עברי — KITAV</title>
<style>
body{{font-family:Arial,sans-serif;background:#f3f5f8;color:#182230;margin:0;padding:22px;line-height:1.6}}
main{{max-width:1100px;margin:auto}}
section{{background:#fff;border:1px solid #dce2e9;border-radius:12px;padding:16px;margin:12px 0}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px}}
.card{{background:#f8fafc;border:1px solid #e4e8ee;border-radius:9px;padding:12px}}
.value{{font-size:22px;font-weight:700;font-variant-numeric:tabular-nums}}
.muted{{color:#647184;font-size:13px}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid #e5e9ef;padding:8px;text-align:right}}
th{{background:#f8fafc;position:sticky;top:0}}
.wrap{{overflow:auto;max-height:580px}}
</style>
</head>
<body><main>
<h1>בדיקת זיהוי כתב יד עברי — KITAV</h1>
<p class="muted">נוצר: {html.escape(str(report.get('created_utc', '')))} · {html.escape(str(dataset.get('id', '')))} · תצורה: {html.escape(str(dataset.get('config', '')))} · מודל: {model_label} · רישיון: {model_licence}</p>
<section><h2>היקף ההרצה</h2>
<div class="grid">
<div class="card"><div class="muted">שורות שנבדקו</div><div class="value">{report.get('lines_evaluated', 0)}</div></div>
<div class="card"><div class="muted">קריאות מוצלחות</div><div class="value">{report.get('successful_reads', 0)}</div></div>
<div class="card"><div class="muted">פלטים ריקים</div><div class="value">{report.get('blank_outputs', 0)}</div></div>
<div class="card"><div class="muted">שגיאות קריאה/חיתוך</div><div class="value">{int(report.get('read_errors', 0)) + int(report.get('crop_or_dataset_errors', 0))}</div></div>
</div></section>
<section><h2>מדדי השוואה — ללא פלטים ריקים ושגיאות</h2>
<div class="grid">
<div class="card"><div class="muted">CER חציוני</div><div class="value">{percent(nonblank_metrics.get('median_cer'))}</div></div>
<div class="card"><div class="muted">CER מיקרו</div><div class="value">{percent(nonblank_metrics.get('micro_cer'))}</div></div>
<div class="card"><div class="muted">WER חציוני</div><div class="value">{percent(nonblank_metrics.get('median_wer'))}</div></div>
<div class="card"><div class="muted">WER מיקרו</div><div class="value">{percent(nonblank_metrics.get('micro_wer'))}</div></div>
<div class="card"><div class="muted">כיסוי מילים מיקרו</div><div class="value">{percent(nonblank_metrics.get('micro_word_coverage'))}</div></div>
</div>
<p class="muted">מתאים להשוואת קריאה בשורות שנקראו. מספר הפלטים הריקים והשגיאות מוצג בנפרד למעלה.</p></section>
<section><h2>מדדי כלל הדגימות — כולל פלטים ריקים ושגיאות</h2>
<div class="grid">
<div class="card"><div class="muted">CER מיקרו</div><div class="value">{percent(all_metrics.get('micro_cer'))}</div></div>
<div class="card"><div class="muted">WER מיקרו</div><div class="value">{percent(all_metrics.get('micro_wer'))}</div></div>
<div class="card"><div class="muted">כיסוי מילים מיקרו</div><div class="value">{percent(all_metrics.get('micro_word_coverage'))}</div></div>
</div>
<p class="muted">מדדים אלה מענישים גם שורות ריקות ושגיאות, כדי להציג את השפעת הכשלים על כלל המאגר.</p></section>
<section><h2>פירוט לפי שורה</h2>
<div class="wrap"><table><thead><tr><th>דגימה</th><th>שורה</th><th>מצב</th><th>CER</th><th>WER</th><th>כיסוי מילים</th><th>ביטחון המודל</th></tr></thead>
<tbody>{''.join(rows) or '<tr><td colspan="7">לא נמצאו שורות להערכה</td></tr>'}</tbody></table></div>
</section>
<section><h2>פרטיות וגבולות הבדיקה</h2>
<p>הדוח אינו מכיל תמונות, תמלולי אמת, פלטי OCR, מידע על הכותבים או מזהי תורמים.</p>
<p>הבדיקה משתמשת בחיתוכי שורות שסופקו על ידי מאגר הייחוס. היא מודדת קריאת שורות בלבד ואינה מודדת חלוקה אוטומטית של עמוד לשורות.</p>
<p class="muted">ממוצע הביטחון הוא אות פנימי של המודל ואינו הסתברות לדיוק.</p>
</section>
</main></body></html>"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(body, encoding="utf-8")




def build_reader_comparison_report(
    rows: list[dict[str, Any]],
    apache_reader: Any,
    apache_info: dict[str, Any],
    nc_reader: Any,
    nc_info: dict[str, Any],
    *,
    dataset_info: dict[str, Any],
    config: str,
    max_samples: int | None,
    fast: bool,
) -> dict[str, Any]:
    """Run both readers on the exact same materialized examples and compare metrics only."""
    materialized_rows = list(rows)
    reports: dict[str, dict[str, Any]] = {}
    run_settings: dict[str, dict[str, Any]] = {}
    for kind, reader, model_info in (
        ("apache", apache_reader, apache_info),
        ("nc", nc_reader, nc_info),
    ):
        reports[kind] = evaluate_rows(
            materialized_rows, reader, config=config, max_samples=max_samples
        )
        reports[kind]["model"] = model_info
        run_settings[kind] = reader_run_settings(reader, kind)

    apache_samples = {
        (item["sample_index"], item["line_index"]): item
        for item in reports["apache"]["per_sample"]
    }
    nc_samples = {
        (item["sample_index"], item["line_index"]): item
        for item in reports["nc"]["per_sample"]
    }
    if apache_samples.keys() != nc_samples.keys():
        raise RuntimeError("Reader comparison did not evaluate the same reference samples")

    per_sample = []
    cer_wins = {"nc_better": 0, "tie": 0, "apache_better": 0, "undefined": 0}
    wer_wins = {"nc_better": 0, "tie": 0, "apache_better": 0, "undefined": 0}
    for key in sorted(apache_samples):
        left, right = apache_samples[key], nc_samples[key]
        per_sample.append({
            "sample_index": key[0],
            "line_index": key[1],
            "apache_status": left["status"],
            "nc_status": right["status"],
            "apache_cer": left["cer"],
            "nc_cer": right["cer"],
            "apache_wer": left["wer"],
            "nc_wer": right["wer"],
            "apache_word_coverage": left["word_coverage"],
            "nc_word_coverage": right["word_coverage"],
        })
        for metric, counts in (("cer", cer_wins), ("wer", wer_wins)):
            a, n = left[metric], right[metric]
            if a is None or n is None:
                counts["undefined"] += 1
            elif n < a - 1e-12:
                counts["nc_better"] += 1
            elif a < n - 1e-12:
                counts["apache_better"] += 1
            else:
                counts["tie"] += 1

    def delta(section: str, metric: str) -> float | None:
        a = reports["apache"][section].get(metric)
        n = reports["nc"][section].get(metric)
        return None if a is None or n is None else float(n) - float(a)

    metric_deltas = {
        "including_blank_and_failed_reads": {
            "micro_cer_delta_nc_minus_apache": delta("metrics_including_blank_and_failed_reads", "micro_cer"),
            "micro_wer_delta_nc_minus_apache": delta("metrics_including_blank_and_failed_reads", "micro_wer"),
            "micro_word_coverage_delta_nc_minus_apache": delta("metrics_including_blank_and_failed_reads", "micro_word_coverage"),
        },
        "excluding_blank_and_failed_reads": {
            "micro_cer_delta_nc_minus_apache": delta("metrics_excluding_blank_and_failed_reads", "micro_cer"),
            "micro_wer_delta_nc_minus_apache": delta("metrics_excluding_blank_and_failed_reads", "micro_wer"),
            "micro_word_coverage_delta_nc_minus_apache": delta("metrics_excluding_blank_and_failed_reads", "micro_word_coverage"),
        },
    }
    return {
        "schema": "kitav.hebrew_handwriting_reader_comparison.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_info,
        "evaluation_scope": "paired_line_recognition_on_identical_reference_samples",
        "segmentation_evaluated": False,
        "readers": {
            kind: {
                "model": reports[kind]["model"],
                "run_options": run_settings[kind],
                "lines_evaluated": reports[kind]["lines_evaluated"],
                "successful_reads": reports[kind]["successful_reads"],
                "blank_outputs": reports[kind]["blank_outputs"],
                "read_errors": reports[kind]["read_errors"],
                "crop_or_dataset_errors": reports[kind]["crop_or_dataset_errors"],
                "metrics_including_blank_and_failed_reads": reports[kind]["metrics_including_blank_and_failed_reads"],
                "metrics_excluding_blank_and_failed_reads": reports[kind]["metrics_excluding_blank_and_failed_reads"],
            }
            for kind in ("apache", "nc")
        },
        "comparison": {
            "sample_count": len(per_sample),
            "same_samples_verified": True,
            "cer_per_sample": cer_wins,
            "wer_per_sample": wer_wins,
            "metric_deltas": metric_deltas,
            "interpretation": {
                "cer_wer_delta": "negative means NC had a lower error rate; positive means Apache had a lower error rate",
                "word_coverage_delta": "positive means NC had higher word coverage; negative means Apache had higher word coverage",
                "confidence": "reader confidence is not calibrated accuracy",
            },
        },
        "run_options": {
            "reader": "both",
            "max_samples": max_samples,
            "fast_single_width_scale": bool(fast),
            "readers": run_settings,
        },
        "per_sample_comparison": per_sample,
        "privacy": (
            "No page images, reference text, OCR text, writer demographics, contributor IDs, "
            "or external record identifiers are written to this report."
        ),
    }


def write_reader_comparison_html(report: dict[str, Any], output_path: Path) -> None:
    """Write a local side-by-side dashboard without source or OCR transcripts."""
    def pct(value: Any) -> str:
        return "—" if value is None else f"{float(value) * 100:.2f}%"

    def delta_pct(value: Any) -> str:
        return "—" if value is None else f"{float(value) * 100:+.2f} נק׳ אחוז"

    readers = report.get("readers", {})
    apache = readers.get("apache", {})
    nc = readers.get("nc", {})
    comparison = report.get("comparison", {})
    all_apache = apache.get("metrics_including_blank_and_failed_reads", {})
    all_nc = nc.get("metrics_including_blank_and_failed_reads", {})
    deltas = comparison.get("metric_deltas", {}).get("including_blank_and_failed_reads", {})
    per_rows = []
    for item in report.get("per_sample_comparison", []):
        per_rows.append(
            "<tr>"
            f"<td>{int(item.get('sample_index', 0)) + 1}</td>"
            f"<td>{int(item.get('line_index', 0)) + 1}</td>"
            f"<td>{html.escape(str(item.get('apache_status', '')))}</td>"
            f"<td>{html.escape(str(item.get('nc_status', '')))}</td>"
            f"<td>{pct(item.get('apache_cer'))}</td>"
            f"<td>{pct(item.get('nc_cer'))}</td>"
            f"<td>{pct(item.get('apache_wer'))}</td>"
            f"<td>{pct(item.get('nc_wer'))}</td>"
            "</tr>"
        )

    def model_label(info: dict[str, Any]) -> str:
        model = html.escape(str(info.get("model", "")))
        licence = html.escape(str(info.get("licence", "לא צוין")))
        return f"{model}<br><span class='muted'>רישיון: {licence}</span>"

    dataset = report.get("dataset", {})
    body = f"""<!doctype html>
<html lang="he" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>השוואת קוראי כתב יד עברי — KITAV</title>
<style>
body{{font-family:Arial,sans-serif;background:#f3f5f8;color:#182230;margin:0;padding:22px;line-height:1.6}}
main{{max-width:1200px;margin:auto}}
section{{background:#fff;border:1px solid #dce2e9;border-radius:12px;padding:16px;margin:12px 0}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px}}
.card{{background:#f8fafc;border:1px solid #e4e8ee;border-radius:9px;padding:12px}}
.value{{font-size:20px;font-weight:700;font-variant-numeric:tabular-nums}}
.muted{{color:#647184;font-size:12px}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid #e5e9ef;padding:8px;text-align:right}}
th{{background:#f8fafc;position:sticky;top:0}}
.wrap{{overflow:auto;max-height:620px}}
</style>
</head>
<body><main>
<h1>השוואת זיהוי כתב יד עברי — KITAV</h1>
<p class="muted">נוצר: {html.escape(str(report.get('created_utc', '')))} · מאגר: {html.escape(str(dataset.get('id', '')))} · תצורה: {html.escape(str(dataset.get('config', '')))} · דוגמאות: {comparison.get('sample_count', 0)}</p>
<section><h2>הקוראים שנבדקו</h2>
<table><thead><tr><th>קורא</th><th>זיהוי</th><th>שורות</th><th>הצלחות</th><th>ריקות</th><th>שגיאות קריאה</th><th>שגיאות נתונים/חיתוך</th></tr></thead><tbody>
<tr><td>Apache</td><td>{model_label(apache.get('model', {}))}</td><td>{apache.get('lines_evaluated', 0)}</td><td>{apache.get('successful_reads', 0)}</td><td>{apache.get('blank_outputs', 0)}</td><td>{apache.get('read_errors', 0)}</td><td>{apache.get('crop_or_dataset_errors', 0)}</td></tr>
<tr><td>NC</td><td>{model_label(nc.get('model', {}))}</td><td>{nc.get('lines_evaluated', 0)}</td><td>{nc.get('successful_reads', 0)}</td><td>{nc.get('blank_outputs', 0)}</td><td>{nc.get('read_errors', 0)}</td><td>{nc.get('crop_or_dataset_errors', 0)}</td></tr>
</tbody></table></section>
<section><h2>מדדי כלל הדוגמאות — כולל שורות ריקות ושגיאות</h2>
<table><thead><tr><th>מדד</th><th>Apache</th><th>NC</th><th>הפרש NC פחות Apache</th></tr></thead><tbody>
<tr><td>CER מיקרו</td><td>{pct(all_apache.get('micro_cer'))}</td><td>{pct(all_nc.get('micro_cer'))}</td><td>{delta_pct(deltas.get('micro_cer_delta_nc_minus_apache'))}</td></tr>
<tr><td>WER מיקרו</td><td>{pct(all_apache.get('micro_wer'))}</td><td>{pct(all_nc.get('micro_wer'))}</td><td>{delta_pct(deltas.get('micro_wer_delta_nc_minus_apache'))}</td></tr>
<tr><td>כיסוי מילים</td><td>{pct(all_apache.get('micro_word_coverage'))}</td><td>{pct(all_nc.get('micro_word_coverage'))}</td><td>{delta_pct(deltas.get('micro_word_coverage_delta_nc_minus_apache'))}</td></tr>
</tbody></table>
<p class="muted">CER ו-WER נמוכים יותר טובים. כיסוי מילים גבוה יותר טוב. בהפרשי CER/WER, מספר שלילי מעדיף את NC; בהפרש כיסוי מילים, מספר חיובי מעדיף את NC.</p></section>
<section><h2>השוואה לפי שורה</h2>
<div class="grid">
<div class="card"><div class="muted">NC עם CER נמוך יותר</div><div class="value">{comparison.get('cer_per_sample', {}).get('nc_better', 0)}</div></div>
<div class="card"><div class="muted">תיקו ב-CER</div><div class="value">{comparison.get('cer_per_sample', {}).get('tie', 0)}</div></div>
<div class="card"><div class="muted">Apache עם CER נמוך יותר</div><div class="value">{comparison.get('cer_per_sample', {}).get('apache_better', 0)}</div></div>
</div>
<div class="wrap"><table><thead><tr><th>דגימה</th><th>שורה</th><th>Apache מצב</th><th>NC מצב</th><th>Apache CER</th><th>NC CER</th><th>Apache WER</th><th>NC WER</th></tr></thead>
<tbody>{''.join(per_rows) or '<tr><td colspan="8">לא נמצאו דוגמאות להשוואה</td></tr>'}</tbody></table></div></section>
<section><h2>גבולות הבדיקה</h2>
<p>שני הקוראים קיבלו את אותן תמונות ייחוס ואת אותן תיבות חיתוך. הבדיקה מודדת זיהוי שורות, לא חלוקה אוטומטית של עמוד.</p>
<p>הדוח אינו כולל תמונות, תמלולי אמת, פלטי OCR, פרטי כותבים או מזהי תורמים.</p>
<p>קורא NC כפוף לרישיון CC-BY-NC-SA-4.0 ואינו מיועד לשימוש מסחרי.</p>
<p class="muted">ביטחון פנימי של מודל אינו הסתברות מכוילת לדיוק.</p>
</section>
</main></body></html>"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(body, encoding="utf-8")


def load_reader(reader_kind: str = "apache"):
    """Load one explicit, checksum-verified HeOCR line reader.

    The default Apache reader ships in the HeOCR wheel. The optional NC reader
    is never downloaded implicitly and is licensed CC-BY-NC-SA-4.0.
    """
    if reader_kind not in {"apache", "nc"}:
        raise ValueError("reader_kind must be 'apache' or 'nc'")

    version = importlib.metadata.version("heocr")
    if version != "0.4.23":
        raise RuntimeError(f"Expected HeOCR 0.4.23 in the isolated environment; found {version}")

    if reader_kind == "nc":
        try:
            from heocr.ocr.handwriting_nc import load as load_nc_reader, primary_pin
            nc_reader, tool, pins = load_nc_reader()
        except Exception as exc:
            raise RuntimeError(
                "The optional non-commercial handwriting reader is unavailable or failed its SHA-256 checks. "
                "Install it explicitly in the HeOCR environment with "
                "'heocr --download-model heocr-reader-handwriting-nc'. "
                "Its model licence is CC-BY-NC-SA-4.0 (non-commercial use only)."
            ) from exc
        primary_sha = primary_pin(pins).removeprefix("sha256:")
        return nc_reader, {
            "package": "HeOCR",
            "version": version,
            "model": tool,
            "reader_kind": "nc",
            "licence": getattr(nc_reader, "licence", "CC-BY-NC-SA-4.0"),
            "sha256": primary_sha,
            "files_sha256": {
                name: value.removeprefix("sha256:")
                for name, value in sorted(pins.items())
            },
            "inference_provider": "CPUExecutionProvider",
        }

    from heocr import models
    from heocr.ocr.handwriting_lines import ALPHABET_SHA256, PRIORS_SHA256
    from heocr.ocr.handwriting_reader import HandwritingLineReader

    model = models.HANDWRITING_READER
    model_path = models.locate(model)
    data_dir = models.bundled_dir()
    return HandwritingLineReader(
        model_path,
        data_dir / "heocr_lines_handwriting.alphabet.json",
        data_dir / "heocr_lines_handwriting.priors.json.gz",
        model_sha256=model.sha256,
        alphabet_sha256=ALPHABET_SHA256,
        priors_sha256=PRIORS_SHA256,
    ), {
        "package": "HeOCR",
        "version": version,
        "model": model.public_id,
        "reader_kind": "apache",
        "licence": model.licence,
        "sha256": model.sha256,
        "inference_provider": "CPUExecutionProvider",
    }


def configure_fast_reader(reader: Any, reader_kind: str) -> None:
    """Use one recognition scale for a quick smoke run, without changing the model."""
    if reader_kind == "nc":
        inner_reader = getattr(reader, "reader", None)
        if inner_reader is None or not hasattr(inner_reader, "tta"):
            raise TypeError("The NC reader does not expose its test-time augmentation setting")
        inner_reader.tta = 1
    else:
        reader.scales = (1.0,)


def reader_run_settings(reader: Any, reader_kind: str) -> dict[str, Any]:
    """Record the effective scale count for both HeOCR reader interfaces."""
    if reader_kind == "nc":
        inner_reader = getattr(reader, "reader", None)
        if inner_reader is None or not isinstance(getattr(inner_reader, "tta", None), int):
            raise TypeError("The NC reader does not expose its test-time augmentation count")
        return {"reader_scales": None, "reader_tta_views": inner_reader.tta}
    scales = tuple(getattr(reader, "scales", ()))
    return {"reader_scales": list(scales), "reader_tta_views": len(scales)}


def load_huggingface_dataset(dataset_id: str, config: str, split: str):
    """Load only after the user has accepted the dataset's access terms in Hugging Face."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Optional package 'datasets' is missing. Install it in .venv-heocr with: "
            "python -m pip install datasets"
        ) from exc
    return load_dataset(dataset_id, config, split=split)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate HeOCR handwriting line recognition on an authorized local HF dataset."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--config", choices=SUPPORTED_CONFIGS, default="lines")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--reader", choices=("apache", "nc", "both"), default="apache",
        help="apache: bundled default; nc: optional non-commercial reader; both: paired comparison on identical samples.",
    )
    parser.add_argument("--max-samples", type=int, help="Optional short smoke run; omit for the full split.")
    parser.add_argument("--fast", action="store_true", help="Use only width scale 1.0 (faster, not full model search).")
    parser.add_argument("--output", type=Path, default=Path("results/hebrew_handwriting_benchmark/report.json"))
    parser.add_argument("--open-report", action="store_true", help="Open the generated HTML report after a successful run.")
    args = parser.parse_args(argv)

    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")

    if args.reader == "both":
        # Load both models before fetching the gated dataset, so a missing NC
        # model does not cause an unnecessary dataset download.
        apache_reader, apache_info = load_reader("apache")
        nc_reader, nc_info = load_reader("nc")
        if args.fast:
            configure_fast_reader(apache_reader, "apache")
            configure_fast_reader(nc_reader, "nc")

        dataset = load_huggingface_dataset(args.dataset, args.config, args.split)
        # Materialize the small benchmark once: both readers receive the exact
        # same rows, order, crops and gold references.
        rows = list(dataset)
        dataset_info = {
            "id": args.dataset,
            "config": args.config,
            "split": args.split,
            "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
            "access_note": "User must accept dataset terms before downloading; dataset cache remains local.",
        }
        report = build_reader_comparison_report(
            rows, apache_reader, apache_info, nc_reader, nc_info,
            dataset_info=dataset_info, config=args.config,
            max_samples=args.max_samples, fast=args.fast,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        html_path = args.output.with_suffix(".html")
        write_reader_comparison_html(report, html_path)
        print(json.dumps({
            "report": str(args.output),
            "report_html": str(html_path),
            "dataset": report["dataset"],
            "readers": report["readers"],
            "comparison": report["comparison"],
        }, ensure_ascii=False, indent=2))
        exit_code = 0 if report["comparison"]["sample_count"] > 0 else 1
        if args.open_report and exit_code == 0:
            import webbrowser
            webbrowser.open(html_path.resolve().as_uri())
        return exit_code

    dataset = load_huggingface_dataset(args.dataset, args.config, args.split)
    reader, model_info = load_reader(args.reader)
    if args.fast:
        configure_fast_reader(reader, args.reader)

    report = evaluate_rows(dataset, reader, config=args.config, max_samples=args.max_samples)
    report["dataset"] = {
        "id": args.dataset,
        "config": args.config,
        "split": args.split,
        "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
        "access_note": "User must accept dataset terms before downloading; dataset cache remains local.",
    }
    report["model"] = model_info
    report["run_options"] = {
        "reader": args.reader,
        "max_samples": args.max_samples,
        "fast_single_width_scale": bool(args.fast),
        **reader_run_settings(reader, args.reader),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path = args.output.with_suffix(".html")
    write_html_report(report, html_path)
    print(json.dumps({
        "report": str(args.output),
        "report_html": str(html_path),
        "dataset": report["dataset"],
        "model": report["model"],
        "lines_evaluated": report["lines_evaluated"],
        "successful_reads": report["successful_reads"],
        "blank_outputs": report["blank_outputs"],
        "read_errors": report["read_errors"],
        "metrics_including_blank_and_failed_reads": report["metrics_including_blank_and_failed_reads"],
        "metrics_excluding_blank_and_failed_reads": report["metrics_excluding_blank_and_failed_reads"],
    }, ensure_ascii=False, indent=2))
    exit_code = 0 if report["lines_evaluated"] > 0 and report["crop_or_dataset_errors"] == 0 else 1
    if args.open_report and exit_code == 0:
        import webbrowser
        webbrowser.open(html_path.resolve().as_uri())
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
