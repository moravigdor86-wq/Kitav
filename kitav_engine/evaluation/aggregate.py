"""Aggregate per-document KITAV evaluation reports without exposing transcripts."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
from typing import Any


def _read_report(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid UTF-8 evaluation JSON from {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    benchmark = payload.get("multi_engine_benchmark")
    if not isinstance(benchmark, dict):
        raise ValueError(f"{path} does not contain multi_engine_benchmark; run compare.py on a lab results.json first")
    return payload


def _configuration_group_key(engine_key: str, item: dict[str, Any]) -> str:
    """Separate the same engine when its model or software configuration differs."""
    metadata = item.get("engine_metadata")
    if not isinstance(metadata, dict) or not metadata:
        return engine_key
    encoded = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:10]
    return f"{engine_key}@{fingerprint}"


def _sum_error_rates(items: list[dict[str, Any]], metric_name: str) -> dict[str, Any]:
    edits = 0
    units = 0
    defined_pages = 0
    for item in items:
        metric = item.get(metric_name)
        if not isinstance(metric, dict) or metric.get("defined") is not True:
            continue
        page_edits = metric.get("edits")
        page_units = metric.get("reference_units")
        if not isinstance(page_edits, int) or not isinstance(page_units, int):
            continue
        edits += page_edits
        units += page_units
        defined_pages += 1
    return {
        "rate": edits / units if units else None,
        "edits": edits,
        "reference_units": units,
        "defined": units > 0,
        "pages_with_defined_metric": defined_pages,
        "aggregation": "micro_average_sum_edits_divided_by_sum_reference_units",
    }


def _coverage_counts(items: list[dict[str, Any]], expected_pages: int) -> dict[str, int]:
    return {
        "pages_present": len(items),
        "pages_expected": expected_pages,
        "pages_missing": max(0, expected_pages - len(items)),
        "pages_full_coverage": sum(item.get("coverage_complete") is True for item in items),
        "pages_partial_or_unknown": sum(item.get("coverage_complete") is not True for item in items),
    }


def _line_detection_summary(items: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    if not items:
        return {
            "iou_threshold": threshold,
            "true_positive": 0,
            "false_positive": 0,
            "false_negative": 0,
            "reference_lines": 0,
            "predicted_lines": 0,
            "precision": None,
            "recall": None,
            "f1": None,
            "status": "not_available_no_complete_pages",
            "aggregation": "micro_average_sum_tp_fp_fn_then_recompute_precision_recall_f1",
        }
    tp = sum(int(item.get("true_positive", 0)) for item in items)
    fp = sum(int(item.get("false_positive", 0)) for item in items)
    fn = sum(int(item.get("false_negative", 0)) for item in items)
    predicted = tp + fp
    reference = tp + fn
    precision = tp / predicted if predicted else (1.0 if reference == 0 else 0.0)
    recall = tp / reference if reference else (1.0 if predicted == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "iou_threshold": threshold,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "reference_lines": reference,
        "predicted_lines": predicted,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "aggregation": "micro_average_sum_tp_fp_fn_then_recompute_precision_recall_f1",
    }


def _reading_order_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    concordant = 0
    discordant = 0
    predicted_ties = 0
    reference_ties = 0
    pages_with_order_pairs = 0
    pages_with_complete_order_evidence = 0
    pages_with_partial_line_matches = 0
    pages_without_order_pairs = 0
    eligible_pages = 0
    matched_lines_total = 0
    reference_lines_total = 0

    for item in items:
        metric = item.get("reading_order")
        metric = metric if isinstance(metric, dict) else {}
        reference_lines = int(item.get("reference_lines", 0) or 0)
        matched_lines = int(metric.get("matched_lines", 0) or 0)
        comparable_pairs = int(metric.get("comparable_pairs", 0) or 0)

        concordant += int(metric.get("concordant_pairs", 0))
        discordant += int(metric.get("discordant_pairs", 0))
        predicted_ties += int(metric.get("predicted_ties", 0))
        reference_ties += int(metric.get("reference_ties", 0))
        matched_lines_total += matched_lines
        reference_lines_total += reference_lines

        if reference_lines < 2:
            continue
        eligible_pages += 1
        if comparable_pairs > 0:
            pages_with_order_pairs += 1
        else:
            pages_without_order_pairs += 1

        if matched_lines < reference_lines:
            pages_with_partial_line_matches += 1
        elif comparable_pairs > 0:
            pages_with_complete_order_evidence += 1

    comparable = concordant + discordant + predicted_ties
    return {
        "concordant_pairs": concordant,
        "discordant_pairs": discordant,
        "predicted_ties": predicted_ties,
        "reference_ties": reference_ties,
        "comparable_pairs": comparable,
        "reference_lines": reference_lines_total,
        "matched_lines": matched_lines_total,
        "pages_eligible_for_order": eligible_pages,
        "pages_with_order_pairs": pages_with_order_pairs,
        "pages_without_order_pairs": pages_without_order_pairs,
        "pages_with_partial_line_matches": pages_with_partial_line_matches,
        "pages_with_complete_order_evidence": pages_with_complete_order_evidence,
        "accuracy": concordant / comparable if comparable else None,
        "aggregation": "micro_average_pairwise_order_concordance",
    }


def aggregate_reports(reports: list[dict[str, Any]], source_names: list[str] | None = None) -> dict[str, Any]:
    """Aggregate full-coverage page metrics; partial OCR runs remain visible but unranked."""
    if not reports:
        raise ValueError("at least one evaluation report is required")
    if source_names is None:
        source_names = [f"page_{index + 1}" for index in range(len(reports))]
    if len(source_names) != len(reports):
        raise ValueError("source_names length must match reports length")

    benchmarks = [report["multi_engine_benchmark"] for report in reports]
    reference_pages = [
        benchmark.get("reference", {})
        if isinstance(benchmark.get("reference"), dict) else {}
        for benchmark in benchmarks
    ]
    human_verified_benchmarks = [
        benchmark for benchmark in benchmarks
        if isinstance(benchmark.get("reference"), dict)
        and benchmark["reference"].get("human_verified") is True
    ]
    # Cross-document rankings need both an explicitly human-verified reference
    # and a computed SHA-256 match to the source image used by the OCR run.
    verified_benchmarks = [
        benchmark for report, benchmark in zip(reports, benchmarks)
        if isinstance(benchmark.get("reference"), dict)
        and benchmark["reference"].get("human_verified") is True
        and isinstance(report.get("source_identity"), dict)
        and report["source_identity"].get("same_source_verified") is True
    ]
    verified_reference_pages = [
        benchmark["reference"] for benchmark in verified_benchmarks
    ]
    identity_statuses = [
        report.get("source_identity", {}).get("status", "not_available")
        if isinstance(report.get("source_identity"), dict) else "not_available"
        for report in reports
    ]

    seen_sources: dict[str, int] = {}
    for index, report in enumerate(reports):
        identity = report.get("source_identity")
        identity = identity if isinstance(identity, dict) else {}
        digest = identity.get("prediction_sha256")
        if digest is None:
            continue
        if not isinstance(digest, str) or len(digest) != 64 or any(
            char not in "0123456789abcdefABCDEF" for char in digest
        ):
            raise ValueError(f"report {index + 1} has an invalid source image SHA-256")
        normalized_digest = digest.lower()
        if normalized_digest in seen_sources:
            raise ValueError(
                f"the same source image appears in reports {seen_sources[normalized_digest] + 1} "
                f"and {index + 1}; remove duplicate evaluation reports before aggregation"
            )
        seen_sources[normalized_digest] = index

    ocr_groups: dict[str, list[dict[str, Any]]] = {}
    line_groups: dict[str, list[dict[str, Any]]] = {}
    ocr_line_groups: dict[str, list[dict[str, Any]]] = {}

    # Only references explicitly marked as human-verified contribute to aggregate rankings.
    for benchmark in verified_benchmarks:
        for key, item in (benchmark.get("ocr_engines") or {}).items():
            if isinstance(item, dict):
                group_key = _configuration_group_key(key, item)
                ocr_groups.setdefault(group_key, []).append(item)
        for key, item in (benchmark.get("line_detection_engines") or {}).items():
            if isinstance(item, dict) and "true_positive" in item:
                group_key = _configuration_group_key(key, item)
                line_groups.setdefault(group_key, []).append(item)
        for key, item in (benchmark.get("ocr_line_engines") or {}).items():
            if isinstance(item, dict):
                group_key = _configuration_group_key(key, item)
                ocr_line_groups.setdefault(group_key, []).append(item)

    ocr_results: dict[str, Any] = {}
    for key, items in ocr_groups.items():
        full = [item for item in items if item.get("coverage_complete") is True]
        ocr_results[key] = {
            "source": items[0].get("source"),
            "engine_metadata": items[0].get("engine_metadata"),
            **_coverage_counts(items, len(verified_benchmarks)),
            "character_count_sum_full_coverage": sum(int(item.get("character_count", 0)) for item in full),
            "cer": _sum_error_rates(full, "cer"),
            "wer": _sum_error_rates(full, "wer"),
        }

    line_results: dict[str, Any] = {}
    for key, items in line_groups.items():
        thresholds = {float(item.get("iou_threshold", 0.5)) for item in items}
        if len(thresholds) != 1:
            raise ValueError(f"line IoU threshold differs between reports for engine {key}")
        threshold = next(iter(thresholds))
        # Missing coverage metadata is unknown, not proof of a complete run.
        full = [item for item in items if item.get("coverage_complete") is True]
        line_results[key] = {
            "source": items[0].get("source"),
            "engine_metadata": items[0].get("engine_metadata"),
            "pages_present": len(items),
            "pages_expected": len(verified_benchmarks),
            "pages_full_coverage": len(full),
            "pages_partial": len(items) - len(full),
            "pages_missing": max(0, len(verified_benchmarks) - len(items)),
            **_line_detection_summary(full, threshold),
            "reading_order": _reading_order_summary(full),
        }

    ocr_line_results: dict[str, Any] = {}
    for key, items in ocr_line_groups.items():
        full = [item for item in items if item.get("coverage_complete") is True]
        line_truth_items = [
            item.get("text", {})
            for item in full
            if isinstance(item.get("text"), dict) and item.get("text", {}).get("status") == "evaluated"
        ]
        ocr_line_results[key] = {
            "source": items[0].get("source"),
            "engine_metadata": items[0].get("engine_metadata"),
            **_coverage_counts(items, len(verified_benchmarks)),
            "pages_with_line_text_reference": len(line_truth_items),
            "pages_without_line_text_reference": len(full) - len(line_truth_items),
            "cer": _sum_error_rates(line_truth_items, "cer"),
            "wer": _sum_error_rates(line_truth_items, "wer"),
            "matched_reference_lines": sum(int(item.get("matched_reference_lines", 0)) for item in line_truth_items),
            "unmatched_reference_lines": sum(int(item.get("unmatched_reference_lines", 0)) for item in line_truth_items),
        }

    ocr_ranking = sorted(
        (
            key for key, value in ocr_results.items()
            if value["cer"]["defined"]
            and value["wer"]["defined"]
            and value["cer"]["pages_with_defined_metric"] == len(verified_benchmarks)
            and value["wer"]["pages_with_defined_metric"] == len(verified_benchmarks)
            and value["pages_present"] == len(verified_benchmarks)
            and value["pages_full_coverage"] == len(verified_benchmarks)
            and len(verified_benchmarks) > 0
        ),
        key=lambda key: (
            ocr_results[key]["cer"]["rate"],
            ocr_results[key]["wer"]["rate"] if ocr_results[key]["wer"]["defined"] else float("inf"),
        ),
    )
    line_ocr_ranking = sorted(
        (
            key for key, value in ocr_line_results.items()
            if value["cer"]["defined"]
            and value["wer"]["defined"]
            and value["cer"]["pages_with_defined_metric"] == len(verified_benchmarks)
            and value["wer"]["pages_with_defined_metric"] == len(verified_benchmarks)
            and value["pages_partial_or_unknown"] == 0
            and value["pages_without_line_text_reference"] == 0
            and value["pages_full_coverage"] == len(verified_benchmarks)
            and value["pages_present"] == len(verified_benchmarks)
            and len(verified_benchmarks) > 0
        ),
        key=lambda key: (
            ocr_line_results[key]["cer"]["rate"],
            ocr_line_results[key]["wer"]["rate"] if ocr_line_results[key]["wer"]["defined"] else float("inf"),
        ),
    )
    line_ranking = sorted(
        (
            key for key, value in line_results.items()
            if value["pages_full_coverage"] == len(verified_benchmarks)
            and len(verified_benchmarks) > 0
        ),
        key=lambda key: (-line_results[key]["f1"], -line_results[key]["recall"], -line_results[key]["precision"]),
    )
    reading_order_ranking = sorted(
        (
            key for key, value in line_results.items()
            if value["pages_full_coverage"] == len(verified_benchmarks)
            and len(verified_benchmarks) > 0
            and value.get("reading_order", {}).get("accuracy") is not None
            and value.get("reading_order", {}).get("pages_eligible_for_order", 0) > 0
            and value.get("reading_order", {}).get("pages_with_complete_order_evidence", 0)
                == value.get("reading_order", {}).get("pages_eligible_for_order", 0)
        ),
        key=lambda key: -line_results[key]["reading_order"]["accuracy"],
    )

    return {
        "schema": "kitav.evaluation.aggregate.v1",
        "document_count": len(reports),
        "metric_page_count": len(verified_benchmarks),
        "reference": {
            "human_verified_pages": len(human_verified_benchmarks),
            "pages_not_marked_human_verified_excluded": len(reports) - len(human_verified_benchmarks),
            "human_verified_pages_excluded_unverified_source": (
                len(human_verified_benchmarks) - len(verified_benchmarks)
            ),
            "total_reference_lines": sum(int(item.get("line_count") or 0) for item in verified_reference_pages),
            "total_reference_characters": sum(int(item.get("character_count") or 0) for item in verified_reference_pages),
            "metric_scope": (
                "only pages explicitly marked human_verified=true and with a computed "
                "source image SHA-256 match contribute to aggregate engine metrics and rankings"
            ),
        },
        "source_identity": {
            "verified_match_pages": identity_statuses.count("verified_match"),
            "expected_hash_matches_run_pages": identity_statuses.count("expected_hash_matches_run"),
            "partial_identity_pages": identity_statuses.count("partial_identity"),
            "not_available_pages": identity_statuses.count("not_available"),
        },
        "ocr_engines": ocr_results,
        "line_detection_engines": line_results,
        "ocr_line_engines": ocr_line_results,
        "rankings": {
            "ocr_by_lowest_cer_then_wer": ocr_ranking,
            "line_ocr_by_lowest_cer_then_wer": line_ocr_ranking,
            "line_detection_by_highest_f1": line_ranking,
            "reading_order_by_highest_accuracy": reading_order_ranking,
        },
        "documents": [
            {
                "name": source_names[index],
                "human_verified": reference_pages[index].get("human_verified") is True
                if index < len(reference_pages) else False,
                "source_identity": identity_statuses[index],
                "included_in_aggregate_metrics": (
                    isinstance(benchmarks[index].get("reference"), dict)
                    and benchmarks[index]["reference"].get("human_verified") is True
                    and isinstance(reports[index].get("source_identity"), dict)
                    and reports[index]["source_identity"].get("same_source_verified") is True
                ),
            }
            for index in range(len(reports))
        ],
        "interpretation": {
            "cer_wer": "micro-averaged: sum edit counts divided by sum reference units; lower is better",
            "line_f1": "micro-averaged by summing TP/FP/FN then recomputing precision, recall and F1",
            "partial_ocr": "partial or unknown-coverage OCR results remain visible in coverage counts but are excluded from full-coverage metrics and rankings",
            "source_identity": "pages without a computed SHA-256 match to the run image are excluded from cross-document metrics and rankings",
            "duplicate_sources": "repeated source image hashes are rejected to prevent counting the same page more than once",
            "privacy": "This aggregate contains metrics and document labels only; no source transcripts or OCR output text.",
        },
    }


def _rate(metric: Any) -> str:
    if not isinstance(metric, dict) or metric.get("defined") is not True or metric.get("rate") is None:
        return "לא זמין"
    return f'{float(metric["rate"]) * 100:.2f}%'


def render_aggregate_html(result: dict[str, Any]) -> str:
    """Create a transcript-free aggregate dashboard."""
    esc = lambda value: html.escape(str(value), quote=True)

    def configuration_label(item: Any) -> str:
        metadata = item.get("engine_metadata") if isinstance(item, dict) else None
        if not isinstance(metadata, dict) or not metadata:
            return "לא תועד"
        return esc(json.dumps(metadata, ensure_ascii=False, sort_keys=True))

    def percentage(value: Any) -> str:
        return f"{float(value) * 100:.2f}%" if isinstance(value, (int, float)) else "לא זמין"

    ocr_rows = []
    for key, item in result.get("ocr_engines", {}).items():
        ocr_rows.append(
            f"<tr><td>{esc(key)}</td><td>{_rate(item.get('cer'))}</td><td>{_rate(item.get('wer'))}</td>"
            f"<td>{item.get('pages_full_coverage', 0)}/{item.get('pages_present', 0)}; חסרים: {item.get('pages_missing', 0)}</td>"
            f"<td>{configuration_label(item)}</td></tr>"
        )

    line_rows = []
    for key, item in result.get("line_detection_engines", {}).items():
        order = item.get("reading_order") if isinstance(item.get("reading_order"), dict) else {}
        order_cell = (
            f"{float(order['accuracy']) * 100:.2f}% "
            f"({order.get('concordant_pairs', 0)} נכון / "
            f"{order.get('discordant_pairs', 0)} שגוי / "
            f"{order.get('predicted_ties', 0)} תיקו; "
            f"כיסוי שורות מלא: {order.get('pages_with_complete_order_evidence', 0)}"
            f"/{order.get('pages_eligible_for_order', 0)})"
            if order.get("accuracy") is not None else "לא זמין"
        )
        line_rows.append(
            f"<tr><td>{esc(key)}</td><td>{percentage(item.get('precision'))}</td>"
            f"<td>{percentage(item.get('recall'))}</td><td>{percentage(item.get('f1'))}</td>"
            f"<td>{esc(order_cell)}</td>"
            f"<td>{item['true_positive']} / {item['false_positive']} / {item['false_negative']}</td>"
            f"<td>{item.get('pages_full_coverage', 0)}/{item.get('pages_expected', 0)}; חלקיים: {item.get('pages_partial', 0)}; חסרים: {item.get('pages_missing', 0)}</td>"
            f"<td>{configuration_label(item)}</td></tr>"
        )

    line_ocr_rows = []
    for key, item in result.get("ocr_line_engines", {}).items():
        line_ocr_rows.append(
            f"<tr><td>{esc(key)}</td><td>{_rate(item.get('cer'))}</td><td>{_rate(item.get('wer'))}</td>"
            f"<td>{item.get('pages_full_coverage', 0)}/{item.get('pages_present', 0)}; חסרים: {item.get('pages_missing', 0)}</td>"
            f"<td>{configuration_label(item)}</td></tr>"
        )

    document_rows = []
    for doc in result.get("documents", []):
        document_rows.append(
            f"<tr><td>{esc(doc.get('name'))}</td>"
            f"<td>{'מאומת' if doc.get('human_verified') else 'לא סומן כמאומת'}</td>"
            f"<td>{esc(doc.get('source_identity'))}</td>"
            f"<td>{'נכלל' if doc.get('included_in_aggregate_metrics') else 'לא נכלל'}</td></tr>"
        )

    def table(title: str, headers: list[str], rows: list[str]) -> str:
        header_html = "".join(f"<th>{esc(item)}</th>" for item in headers)
        body_html = "".join(rows) or f'<tr><td colspan="{len(headers)}">אין נתונים זמינים</td></tr>'
        return f"<section><h2>{esc(title)}</h2><table><thead><tr>{header_html}</tr></thead><tbody>{body_html}</tbody></table></section>"

    rankings = result.get("rankings", {})
    sections = [
        f'<section><h2>סיכום</h2><p>מסמכים: <b>{result.get("document_count", 0)}</b> · '
        f'עמודים עם תמלול שסומן כמאומת: <b>{result.get("reference", {}).get("human_verified_pages", 0)}</b> · '
        f'עמודים שלא נכללו כי לא סומנו כמאומתים: <b>{result.get("reference", {}).get("pages_not_marked_human_verified_excluded", 0)}</b> · '
        f'עמודים מאומתים ללא SHA מקור מאומת: <b>{result.get("reference", {}).get("human_verified_pages_excluded_unverified_source", 0)}</b></p></section>',
        table("OCR בעמוד שלם", ["מנוע", "CER", "WER", "עמודים בכיסוי מלא", "גרסה וטביעות מודלים"], ocr_rows),
        table("חלוקת שורות", ["מנוע", "Precision", "Recall", "F1", "סדר קריאה", "TP / FP / FN", "עמודים בכיסוי מלא / חלקי / חסרים", "גרסה וטביעות מודלים"], line_rows),
        table("OCR לפי שורה", ["מנוע", "CER", "WER", "עמודים בכיסוי מלא", "גרסה וטביעות מודלים"], line_ocr_rows),
        table("עמודים שנכללו", ["מזהה", "אימות אנושי", "זהות מקור", "במדדים המאוחדים"], document_rows),
        "<section><h2>דירוגים</h2><ul>"
        + "".join(
            f"<li><b>{esc(label)}:</b> {esc(' ← '.join(rankings.get(key, [])) or 'אין דירוג')}</li>"
            for label, key in (
                ("OCR בעמוד", "ocr_by_lowest_cer_then_wer"),
                ("OCR לפי שורה", "line_ocr_by_lowest_cer_then_wer"),
                ("חלוקת שורות", "line_detection_by_highest_f1"),
                ("סדר קריאה", "reading_order_by_highest_accuracy"),
            )
        )
        + "</ul></section>",
        '<section><h2>הערות</h2><p>מדדי CER/WER משוקללים לפי מספר התווים והמילים בקובצי האמת. F1 של חלוקת שורות מחושב מחדש מסכום TP/FP/FN. תוצאות חלקיות נשארות במידע הכיסוי אך אינן נכנסות לדירוג כיסוי מלא. תצורות OCR שונות מוצגות בנפרד. דוח זה אינו כולל תמלולים.</p></section>',
    ]
    return (
        '<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>סיכום הערכות KITAV</title>'
        '<style>body{font-family:Arial,sans-serif;background:#f2f5f8;color:#182230;margin:0;padding:20px;line-height:1.6}'
        'main{max-width:1100px;margin:auto}h1{font-size:25px}section{background:#fff;border:1px solid #dce2e9;border-radius:12px;padding:15px;margin:12px 0;overflow-x:auto}'
        'table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:right;padding:8px;border-bottom:1px solid #e5e9ef;vertical-align:top}'
        'th{background:#f6f8fa;white-space:nowrap}@media(max-width:700px){body{padding:8px}section{padding:10px}}</style></head>'
        '<body><main><h1>סיכום הערכות KITAV</h1><p>דוח מאוחד מקומי · ללא תוכן התמלולים</p>'
        + "".join(sections) + "</main></body></html>"
    )



def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate local KITAV evaluation JSON reports across multiple pages."
    )
    parser.add_argument("reports", nargs="+", type=Path, help="evaluation.json files created by compare.py")
    parser.add_argument("--output", type=Path, default=Path("results/aggregate.json"))
    args = parser.parse_args(argv)

    try:
        reports = [_read_report(path) for path in args.reports]
        result = aggregate_reports(
            reports,
            [f"{path.parent.name}/{path.stem}" if path.parent.name else path.stem for path in args.reports],
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))

    requested_target = args.output.expanduser().resolve()
    if requested_target.suffix.lower() == ".html":
        html_target = requested_target
        json_target = requested_target.with_suffix(".json")
    else:
        json_target = requested_target
        html_target = requested_target.with_suffix(".html")
    json_target.parent.mkdir(parents=True, exist_ok=True)
    html_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    html_target.write_text(render_aggregate_html(result), encoding="utf-8")
    print(json.dumps({"report": str(json_target), "html_report": str(html_target)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
