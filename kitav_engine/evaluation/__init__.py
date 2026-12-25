"""Local evaluation tools for human-verified OCR and line annotations."""

from .metrics import (
    bbox_iou,
    character_error_rate,
    edit_distance,
    evaluate_document_payloads,
    line_detection_metrics,
    word_error_rate,
)

__all__ = [
    "bbox_iou",
    "character_error_rate",
    "edit_distance",
    "evaluate_document_payloads",
    "line_detection_metrics",
    "word_error_rate",
]
