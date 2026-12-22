# -*- coding: utf-8 -*-
"""Automatic OCR route selection for Kitav.

The router runs available internal OCR routes, scores only observable output
quality signals, and returns one result. Its score is a heuristic ranking aid,
not a calibrated probability of transcription correctness.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

_HEBREW_RE = re.compile(r"[\u0590-\u05ff]")
_WORD_RE = re.compile(r"[\w\u0590-\u05ff]+", re.UNICODE)
_ALLOWED_WORD_CHARS = re.compile(r"^[\w\u0590-\u05ff'׳״־־]+$", re.UNICODE)


def _as_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def score_ocr_result(result: dict[str, Any]) -> dict[str, Any]:
    """Rank observable output structure; this is not a calibrated OCR metric."""
    text = unicodedata.normalize("NFC", str(result.get("text") or ""))
    compact = [ch for ch in text if not ch.isspace()]
    letters = [ch for ch in compact if unicodedata.category(ch).startswith("L")]
    hebrew_count = sum(1 for ch in letters if _HEBREW_RE.fullmatch(ch))
    alnum_count = sum(
        1 for ch in compact
        if unicodedata.category(ch).startswith("L") or unicodedata.category(ch) == "Nd"
    )
    raw_tokens = re.findall(r"\S+", text)
    valid_tokens = [
        token for token in raw_tokens
        if any(unicodedata.category(ch)[0] in {"L", "N"} for ch in token)
        and sum(unicodedata.category(ch)[0] in {"L", "N"} for ch in token) / max(1, len(token)) >= 0.65
    ]
    token_integrity = len(valid_tokens) / max(1, len(raw_tokens))
    hebrew_ratio = hebrew_count / max(1, len(letters))
    content_ratio = alnum_count / max(1, len(compact))

    hebrew_words = re.findall(r"[\u05d0-\u05ea]+", text)
    all_words = re.findall(r"[\u05d0-\u05eaA-Za-z]+|\d+", text)
    hebrew_word_share = len(hebrew_words) / max(1, len(all_words))
    average_hebrew_word_length = sum(map(len, hebrew_words)) / max(1, len(hebrew_words))
    single_letter_ratio = sum(1 for word in hebrew_words if len(word) == 1) / max(1, len(hebrew_words))
    common_hebrew_words = {
        "של", "את", "על", "עם", "לא", "כי", "זה", "זו", "הוא", "היא", "לי", "לך", "אם", "כל", "גם",
        "מן", "אל", "בין", "אשר", "אין", "יש", "בו", "בה", "לו", "לה", "או", "אך", "רק", "כבר",
        "היה", "היו", "מה", "מי", "אני", "אנחנו", "הם", "הן", "לנו", "לכם", "הזה", "הזאת"
    }
    common_word_ratio = sum(1 for word in hebrew_words if word in common_hebrew_words) / max(1, len(hebrew_words))
    word_length_signal = min(1.0, average_hebrew_word_length / 4.2)
    lexical_shape = (0.62 * word_length_signal
                     + 0.23 * (1.0 - single_letter_ratio)
                     + 0.15 * min(1.0, common_word_ratio / 0.10))

    repeated = len(re.findall(r"(.)\1{3,}", text))
    repeated_penalty = min(1.0, repeated / max(1.0, len(raw_tokens) / 12.0))

    unread = result.get("unread") if isinstance(result.get("unread"), list) else []
    unread_count = len(unread)
    handwriting = result.get("handwriting_summary")
    handwriting = handwriting if isinstance(handwriting, dict) else {}
    lines_detected = _as_int(handwriting.get("lines_detected"))
    lines_unread = _as_int(handwriting.get("lines_unread"))
    line_unread_ratio = lines_unread / max(1, lines_detected) if lines_detected else 0.0

    record = result.get("record") if isinstance(result.get("record"), dict) else {}
    blocks = record.get("blocks") if isinstance(record.get("blocks"), list) else []
    pages = record.get("pages") if isinstance(record.get("pages"), list) else []
    structural_lines = sum(
        len(block.get("lines") or [])
        for block in blocks if isinstance(block, dict)
    )
    structural_support = 1.0 if structural_lines or result.get("line_count") else (0.35 if text else 0.0)
    if text and not all_words:
        structural_support *= 0.5

    length_support = min(1.0, len(compact) / 120.0)
    unread_penalty = min(1.0, unread_count / 8.0)
    symbol_quality = content_ratio
    components = {
        "hebrew_script": 0.15 * min(1.0, hebrew_ratio / 0.55),
        "text_content": 0.12 * content_ratio,
        "token_integrity": 0.10 * token_integrity,
        "lexical_shape": 0.12 * lexical_shape,
        "hebrew_word_share": 0.08 * min(1.0, hebrew_word_share / 0.75),
        "structural_support": 0.14 * structural_support,
        "text_coverage": 0.08 * length_support,
        "unread_quality": 0.08 * (1.0 - unread_penalty),
        "line_read_quality": 0.05 * (1.0 - min(1.0, line_unread_ratio)),
        "repetition_quality": 0.03 * (1.0 - repeated_penalty),
        "symbol_quality": 0.05 * symbol_quality,
    }
    score = max(0.0, min(100.0, sum(components.values()) * 100.0))

    tess_metrics = result.get("tesseract_metrics") if isinstance(result.get("tesseract_metrics"), dict) else {}
    engine_confidence = tess_metrics.get("mean_confidence")
    try:
        engine_confidence = float(engine_confidence) if engine_confidence is not None else None
    except (TypeError, ValueError):
        engine_confidence = None

    return {
        "score": round(score, 2),
        "signals": {
            "text_characters": len(compact),
            "word_count": len(all_words),
            "hebrew_letter_ratio": round(hebrew_ratio, 4),
            "hebrew_word_share": round(hebrew_word_share, 4),
            "average_hebrew_word_length": round(average_hebrew_word_length, 2),
            "single_letter_word_ratio": round(single_letter_ratio, 4),
            "common_word_ratio": round(common_word_ratio, 4),
            "alphanumeric_ratio": round(content_ratio, 4),
            "token_integrity": round(token_integrity, 4),
            "unread_items": unread_count,
            "detected_handwriting_lines": lines_detected,
            "unread_handwriting_lines": lines_unread,
            "structural_lines": structural_lines,
            "blocks": len(blocks),
            "pages_in_record": len(pages),
            "engine_confidence_not_probability": round(engine_confidence, 2) if engine_confidence is not None else None,
        },
        "components": {key: round(value, 4) for key, value in components.items()},
        "score_kind": "heuristic_route_ranking_not_accuracy_or_probability",
    }


def choose_best_candidate(candidates: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Choose one successful route; ties fall back to the general auto route."""
    successful = [item for item in candidates if isinstance(item.get("result"), dict)]
    if not successful:
        failures = [str(item.get("error") or "כשל לא ידוע") for item in candidates]
        raise RuntimeError("כל מסלולי הזיהוי האוטומטיים נכשלו: " + " | ".join(failures[:3]))

    ranked = []
    for item in successful:
        metrics = score_ocr_result(item["result"])
        ranked.append({**item, "ranking": metrics})

    # Tesseract confidence is only comparable when every candidate exposes it.
    confidence_values = [item["ranking"]["signals"].get("engine_confidence_not_probability") for item in ranked]
    if len(ranked) > 1 and all(value is not None for value in confidence_values):
        for item in ranked:
            confidence = item["ranking"]["signals"]["engine_confidence_not_probability"]
            base = item["ranking"]["score"]
            item["ranking"]["base_score"] = base
            item["ranking"]["score"] = round(base * 0.82 + confidence * 0.18, 2)
            item["ranking"]["confidence_adjustment"] = "applied_only_with_comparable_tesseract_confidence"

    # Deterministic tie-break: prefer HeOCR's general auto router when signals
    # are indistinguishable. This is not a claim that it is more accurate.
    ranked.sort(key=lambda item: (
        item["ranking"]["score"],
        1 if item.get("id") == "print_auto" else 0,
    ), reverse=True)
    winner = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    margin = round(
        winner["ranking"]["score"] - runner_up["ranking"]["score"], 2
    ) if runner_up else None

    if runner_up is None:
        strength = "single_available_route"
    elif margin is not None and margin >= 8.0:
        strength = "clearer_internal_signals"
    elif margin is not None and margin >= 3.0:
        strength = "moderate_internal_difference"
    else:
        strength = "ambiguous_internal_signals"

    winner_signals = winner["ranking"]["signals"]
    comparable_confidence = [value for value in confidence_values if value is not None]
    weak_handwriting_shape = (
        winner_signals.get("average_hebrew_word_length", 0) < 2.5
        and winner_signals.get("hebrew_word_share", 0) < 0.60
        and winner_signals.get("single_letter_word_ratio", 0) > 0.25
    )
    low_engine_confidence = bool(comparable_confidence) and max(comparable_confidence) < 45
    reliability_warning = None
    if low_engine_confidence or weak_handwriting_shape:
        strength = "low_confidence_candidates"
        reliability_warning = (
            "המסלולים הפיקו תוצאות חלשות: ביטחון המנוע נמוך או שמבנה המילים אינו נראה טבעי. "
            "התוצאה שנבחרה היא הטובה ביותר רק ביחס לחלופות הזמינות, ואין לראות בה תמלול אמין."
        )

    route_summaries = []
    for item in ranked:
        route_summaries.append({
            "id": item.get("id"),
            "label": item.get("label"),
            "score": item["ranking"]["score"],
            "signals": item["ranking"]["signals"],
            "error": None,
        })
    for item in candidates:
        if item not in successful:
            route_summaries.append({
                "id": item.get("id"),
                "label": item.get("label"),
                "score": None,
                "signals": {},
                "error": str(item.get("error") or "כשל לא ידוע")[:240],
            })

    decision = {
        "chosen_route": winner.get("id"),
        "chosen_label": winner.get("label"),
        "chosen_score": winner["ranking"]["score"],
        "margin_over_next": margin,
        "decision_strength": strength,
        "reliability_warning": reliability_warning,
        "routes": route_summaries,
        "method": "internal_output_quality_heuristics_with_comparable_confidence_when_available",
        "limitation": (
            "הציון מדרג סימני קריאות ושלמות טכנית בלבד. הוא אינו מדד דיוק OCR, "
            "אינו הסתברות לנכונות, ואינו מחליף השוואה מול תמלול אמת."
        ),
    }
    return winner["result"], decision
