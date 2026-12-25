# -*- coding: utf-8 -*-
"""Optional adapter for a locally authorized HeOCR R4d segmentation model.

This module does not install Kraken, download models, or run text recognition.
It converts Kraken's native line polygons into Kitav's benchmark JSONL format.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any

from PIL import Image

R4D_MODEL = {
    "name": "HeOCR R4d",
    "filename": "heocr-r4d-segmentation.safetensors",
    "version_doi": "10.5281/zenodo.24372337",
    "publication_status": "unpublished",
    "weight_access": "private_storage",
    "downloadable": False,
    "concept_doi": "10.5281/zenodo.24023069",
    "size_bytes": 5_056_800,
    "sha256": "d32cd1a8efe7354445ccfea76551cc9943ca05792c332b5865f9bec985fe7bf7",
    "license": "Apache-2.0",
    "trained_kraken_version": "7.0.2",
    "model_card": "https://htrmopo.inria.fr/models/10.5281-zenodo.24023069/baseline-and-region-segmentation-for-modern-hebrew-document-pages-trained-from-scratch-on-synthetic-pages-segmenter-of-the-heocr-r4d-a1-r3h-pipeline",
    "source_repository": "https://github.com/HeOCR/heocr-engine",
    "download_command": None,
    "training_domain": "synthetic Hebrew pages only",
    "real_scan_evaluation": "not yet reviewed or scored",
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def inspect_model_file(model_path: Path) -> dict[str, Any]:
    """Verify a locally held R4d artifact; public download is currently unavailable."""
    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"קובץ מודל R4d לא נמצא: {path}\n"
            "המשקולות אינן מופצות לציבור לפי הודעת המתחזקים. ה-DOI הישן הוא הפניה ארכיונית בלבד.\n"
            "אין לנסות להוריד באמצעות kraken get. בדוק אם קיים אצלך עותק מורשה מקומי."
        )
    size = path.stat().st_size
    if size != R4D_MODEL["size_bytes"]:
        raise ValueError(
            f"גודל מודל R4d אינו תואם: התקבל {size:,} בתים, "
            f"צפוי {R4D_MODEL['size_bytes']:,}. ייתכן שההורדה חלקית או שהקובץ שונה."
        )
    digest = sha256_file(path)
    if digest.lower() != R4D_MODEL["sha256"]:
        raise ValueError(
            "אימות SHA-256 של מודל R4d נכשל. הקובץ אינו תואם לפרסום הרשמי; "
            "לא ייטען ולא יורץ."
        )
    return {
        "path": str(path),
        "filename": path.name,
        "size_bytes": size,
        "sha256": digest,
        "version_doi": R4D_MODEL["version_doi"],
        "license": R4D_MODEL["license"],
        "verified": True,
    }


def get_kraken_version() -> str:
    try:
        return importlib.metadata.version("kraken")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "Kraken אינו מותקן בסביבת Python הפעילה. התקן אותו בסביבת ניסוי נפרדת; "
            "אין צורך לשנות את התקנת Kitav הראשית."
        ) from exc


def _version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for token in version.split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def load_r4d_model(model_path: Path, allow_unverified_kraken: bool = False):
    """Load R4d through Kraken's public task API, with version guardrails."""
    verified = inspect_model_file(model_path)
    kraken_version = get_kraken_version()
    if kraken_version != R4D_MODEL["trained_kraken_version"]:
        if not allow_unverified_kraken:
            raise RuntimeError(
                f"מודל R4d נבדק בפרסום עם Kraken {R4D_MODEL['trained_kraken_version']}, "
                f"אך בסביבה מותקנת Kraken {kraken_version}.\n"
                "כדי לשמור על ניסוי בר-השוואה, התקן Kraken 7.0.2 בסביבה נפרדת. "
                "אפשר להריץ גרסה אחרת רק עם --allow-unverified-kraken, "
                "וההרצה תסומן כלא מאומתת מבחינת תאימות."
            )
    if not _version_tuple(kraken_version) or _version_tuple(kraken_version)[0] != 7:
        raise RuntimeError(f"גרסת Kraken {kraken_version} אינה נתמכת במתאם R4d זה.")

    try:
        from kraken.tasks import SegmentationTaskModel
        from kraken.configs import SegmentationInferenceConfig
    except Exception as exc:
        raise RuntimeError(
            "התקנת Kraken אינה כוללת את ממשק המשימות הנדרש למודל R4d. "
            "נדרשת גרסה מסדרת Kraken 7 עם SegmentationTaskModel."
        ) from exc

    try:
        model = SegmentationTaskModel.load_model(verified["path"])
    except Exception as exc:
        raise RuntimeError(
            "Kraken לא הצליח לטעון את מודל R4d. בדוק תאימות גרסה, תקינות התקנה וקובץ מודל. "
            f"פרטי השגיאה: {exc}"
        ) from exc
    return model, SegmentationInferenceConfig, kraken_version, verified


def _points(value: Any, minimum: int = 2) -> list[list[float]] | None:
    if value is None:
        return None
    if hasattr(value, "tolist"):
        value = value.tolist()
    try:
        result = [[float(point[0]), float(point[1])] for point in value]
    except (TypeError, ValueError, IndexError):
        return None
    return result if len(result) >= minimum else None


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def segmentation_to_record(segmentation: Any, sample_id: str,
                           image_sha256: str, image_size: tuple[int, int],
                           model_info: dict[str, Any], kraken_version: str,
                           text_direction: str) -> dict[str, Any]:
    """Convert Kraken's segmentation to Kitav's external-prediction record.

    Important: native baseline points are retained as diagnostic metadata only.
    Their Hebrew topline/baseline convention is not asserted here, so they are
    deliberately excluded from Kitav's baseline-distance metric until verified.
    """
    predictions: list[dict[str, Any]] = []
    native_baselines: list[dict[str, Any]] = []
    line_types: dict[str, int] = {}
    line_types_by_prediction: dict[str, str] = {}
    missing_boundaries = 0
    for index, line in enumerate(getattr(segmentation, "lines", None) or []):
        boundary = _points(getattr(line, "boundary", None), minimum=3)
        baseline = _points(getattr(line, "baseline", None), minimum=2)
        tags = _json_safe(getattr(line, "tags", None))
        line_type = None
        if isinstance(tags, dict):
            type_tag = tags.get("type")
            if isinstance(type_tag, list) and type_tag:
                line_type = type_tag[0].get("value") if isinstance(type_tag[0], dict) else type_tag[0]
            elif isinstance(type_tag, str):
                line_type = type_tag
        if line_type:
            line_types[line_type] = line_types.get(line_type, 0) + 1
        pred_id = f"r4d_{index + 1:04d}"
        if line_type:
            line_types_by_prediction[pred_id] = str(line_type)
        if boundary is None:
            missing_boundaries += 1
            continue
        predictions.append({
            "id": pred_id,
            "polygon": boundary,
            "reading_order": index,
            "line_type": line_type,
        })
        if baseline is not None:
            native_baselines.append({"prediction_id": pred_id, "points": baseline})

    regions_out: dict[str, list[list[list[float]]]] = {}
    regions = getattr(segmentation, "regions", None) or {}
    if isinstance(regions, dict):
        for region_type, region_items in regions.items():
            polys = []
            for region in region_items or []:
                poly = _points(getattr(region, "boundary", None), minimum=3)
                if poly is not None:
                    polys.append(poly)
            if polys:
                regions_out[str(region_type)] = polys

    width, height = image_size
    return {
        "sample_id": sample_id,
        "engine": "heocr_r4d",
        "image_sha256": image_sha256,
        "image_width": int(width),
        "image_height": int(height),
        "predictions": predictions,
        "diagnostics": {
            "model": R4D_MODEL["name"],
            "line_count_returned": len(getattr(segmentation, "lines", None) or []),
            "line_count_with_polygon": len(predictions),
            "lines_without_polygon": missing_boundaries,
            "region_counts": {key: len(value) for key, value in regions_out.items()},
            "line_types": line_types,
            "text_direction": text_direction,
            "recognition_run": False,
        },
        "source_record": {
            "model": R4D_MODEL,
            "model_file": model_info,
            "kraken_version": kraken_version,
            "model_version_tested_with": R4D_MODEL["trained_kraken_version"],
            "kraken_version_verified": kraken_version == R4D_MODEL["trained_kraken_version"],
            "native_baselines": native_baselines,
            "line_types_by_prediction": line_types_by_prediction,
            "native_baseline_convention": "not asserted; retained for inspection only",
            "regions": regions_out,
            "reading_order_note": (
                "הסדר שנשמר הוא סדר החזרה של Kraken בלבד. מודל A1 לא הופעל; "
                "אין להתייחס לסדר זה כסדר קריאה עברי מאומת."
            ),
            "segmentation_scope": "R4d geometry only; no OCR recognition",
        },
    }


def predict_page(model: Any, config_class: Any, image: Image.Image,
                 text_direction: str = "horizontal-rl") -> Any:
    """Run only the R4d segmentation model on one PIL image."""
    config = config_class(text_direction=text_direction)
    return model.predict(image, config)


def model_card_summary() -> dict[str, Any]:
    """Return public model facts without claiming evaluation on real scans."""
    return dict(R4D_MODEL)
