# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .io import approve_annotation, create_workspace, import_pagexml, load_dataset, load_sample, register_image, sha256_file
from .core import validate_annotation
from .runner import evaluate_run, import_external_predictions, run_current_local, run_hybrid_local, run_kraken_r4d

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORKSPACE = PROJECT_ROOT / "מעבדת_נתונים"


def _workspace(value: str | None) -> Path:
    return Path(value).expanduser().resolve() if value else DEFAULT_WORKSPACE


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="מעבדת_חלוקת_שורות",
        description="מעבדת בדיקה מדידה לחלוקת שורות בכתב יד – Kitav",
        epilog="למידע בעברית: README_מעבדת_חלוקת_שורות.txt")
    sub = p.add_subparsers(dest="command")

    s = sub.add_parser("init", help="יצירת סביבת מעבדה ריקה")
    s.add_argument("--workspace", help="תיקיית המעבדה")

    s = sub.add_parser("import-pagexml", help="ייבוא מאגר תמונות עם סימוני PAGE XML")
    s.add_argument("--source", required=True, help="תיקיית מקור או ZIP שהורד מראש")
    s.add_argument("--workspace")
    s.add_argument("--dataset-id", default="pinkas")
    s.add_argument("--dataset-name")
    s.add_argument("--license", default="unknown")
    s.add_argument("--citation")
    s.add_argument("--source-url")
    s.add_argument("--train-list", help="קובץ חלוקת אימון רשמי, אם קיים")
    s.add_argument("--test-list", help="קובץ חלוקת בדיקה רשמי, אם קיים")

    s = sub.add_parser("add-image", help="הוספת תמונה מקומית כדוגמה לא מסומנת")
    s.add_argument("--image", required=True)
    s.add_argument("--workspace")
    s.add_argument("--dataset-id", default="modern_handwriting")
    s.add_argument("--sample-id", help="מזהה קצר באנגלית או בעברית")
    s.add_argument("--split", default="unlabelled", choices=["train", "validation", "test", "unlabelled", "unspecified"])
    s.add_argument("--source-label", default="user-provided")

    s = sub.add_parser("approve-annotation", help="אישור מפורש של סימון ידני כ-Ground Truth")
    s.add_argument("--workspace")
    s.add_argument("--dataset-id", required=True)
    s.add_argument("--sample-id", required=True)
    s.add_argument("--split", choices=["train", "validation", "test", "unlabelled", "unspecified"],
                   help="חלוקה מפורשת; אם לא צוין, נשמרת החלוקה הקיימת")

    s = sub.add_parser("validate", help="בדיקת שלמות התמונות וסימוני האמת")
    s.add_argument("--workspace")
    s.add_argument("--dataset-id", required=True)

    s = sub.add_parser("run-current", help="הרצת מנוע החלוקה המקומי על מאגר")
    s.add_argument("--workspace")
    s.add_argument("--dataset-id", required=True)
    s.add_argument("--run-id", help="מזהה הרצה; ברירת מחדל נוצרת אוטומטית")
    s.add_argument("--split", default="all", choices=["all", "train", "validation", "test", "unlabelled", "unspecified"])
    s.add_argument("--project-root", default=str(PROJECT_ROOT))

    s = sub.add_parser("run-hybrid", help="הרצת מנוע החלוקה המשולב: כמה מסכות, הסכמה וקווי שורה")
    s.add_argument("--workspace")
    s.add_argument("--dataset-id", required=True)
    s.add_argument("--run-id", required=True)
    s.add_argument("--split", default="all", choices=["all", "train", "validation", "test", "unlabelled", "unspecified"])
    s.add_argument("--project-root", default=str(PROJECT_ROOT))

    s = sub.add_parser("r4d-info", help="הצגת פרטי מודל R4d, טביעת קובץ והוראות התקנה")

    s = sub.add_parser("run-r4d", help="הרצת מודל HeOCR R4d לחלוקת שורות בלבד")
    s.add_argument("--workspace")
    s.add_argument("--dataset-id", required=True)
    s.add_argument("--run-id", required=True)
    s.add_argument("--model", required=True, help="נתיב לקובץ heocr-r4d-segmentation.safetensors")
    s.add_argument("--split", default="all", choices=["all", "train", "validation", "test", "unlabelled", "unspecified"])
    s.add_argument("--text-direction", default="horizontal-rl",
                   choices=["horizontal-lr", "horizontal-rl", "vertical-lr", "vertical-rl"])
    s.add_argument("--allow-unverified-kraken", action="store_true",
                   help="אישור מפורש להרצה בגרסת Kraken שאינה 7.0.2; תסומן תאימות לא מאומתת")

    s = sub.add_parser("import-predictions", help="ייבוא תוצאות חלוקה ממנוע חיצוני בפורמט JSONL אחיד")
    s.add_argument("--workspace")
    s.add_argument("--dataset-id", required=True)
    s.add_argument("--run-id", required=True)
    s.add_argument("--file", required=True, help="קובץ JSONL; כל שורה מכילה sample_id ו-predictions")
    s.add_argument("--engine-id", required=True)
    s.add_argument("--engine-label", default="External segmentation engine")

    s = sub.add_parser("evaluate", help="הערכת הרצה מול סימוני אמת")
    s.add_argument("--workspace")
    s.add_argument("--dataset-id", required=True)
    s.add_argument("--run-id", required=True)
    s.add_argument("--split", default="test", choices=["test", "train", "validation", "all"])

    return p


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        print("\nהתחלה מהירה: python מעבדת_חלוקת_שורות.py init")
        return 0
    workspace = _workspace(getattr(args, "workspace", None))
    try:
        if args.command == "init":
            create_workspace(workspace)
            result = {"workspace": str(workspace), "status": "created"}
        elif args.command == "import-pagexml":
            result = import_pagexml(
                Path(args.source), workspace, args.dataset_id,
                dataset_name=args.dataset_name, license_name=args.license,
                citation=args.citation, source_url=args.source_url,
                train_file=Path(args.train_list) if args.train_list else None,
                test_file=Path(args.test_list) if args.test_list else None)
        elif args.command == "add-image":
            sample_id = args.sample_id or Path(args.image).stem
            ann_path = register_image(
                workspace, args.dataset_id, Path(args.image), sample_id, args.split,
                {"label": args.source_label})
            result = {"annotation_template": str(ann_path),
                      "message": "נוצרה תבנית לא מסומנת. היא לא תיכלל במדדי דיוק עד לסימון ואימות ידניים."}
        elif args.command == "approve-annotation":
            result = approve_annotation(workspace, args.dataset_id, args.sample_id, args.split)
        elif args.command == "validate":
            dataset_dir, manifest = load_dataset(workspace, args.dataset_id)
            checks = []
            for item in manifest.get("items", []):
                row = {"sample_id": item.get("id"), "ok": True, "errors": []}
                try:
                    image_path, annotation = load_sample(dataset_dir, item)
                    from PIL import Image, ImageOps
                    with Image.open(image_path) as im:
                        im = ImageOps.exif_transpose(im)
                        errors = validate_annotation(annotation, im.width, im.height)
                    if annotation.get("image", {}).get("sha256") != sha256_file(image_path):
                        errors.append("SHA-256 של התמונה אינו תואם לסימון")
                    row["errors"] = errors
                    row["ok"] = not errors
                    row["status"] = annotation.get("annotation_status")
                    row["lines"] = len(annotation.get("lines", []))
                except Exception as exc:
                    row["ok"] = False
                    row["errors"] = [str(exc)]
                checks.append(row)
            result = {"dataset_id": args.dataset_id, "pages": len(checks),
                      "valid_pages": sum(1 for x in checks if x["ok"]),
                      "annotated_ground_truth": sum(1 for x in checks if x.get("status") == "ground_truth" and x["ok"]),
                      "checks": checks}
        elif args.command == "run-current":
            run_id = args.run_id or (__import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S") + "_kitav_local")
            result = run_current_local(workspace, Path(args.project_root).resolve(),
                                       args.dataset_id, run_id, args.split)
        elif args.command == "run-hybrid":
            result = run_hybrid_local(workspace, Path(args.project_root).resolve(),
                                      args.dataset_id, args.run_id, args.split)
        elif args.command == "r4d-info":
            from .r4d import model_card_summary, get_kraken_version
            info = model_card_summary()
            try:
                info["installed_kraken_version"] = get_kraken_version()
            except RuntimeError as exc:
                info["installed_kraken_version"] = None
                info["runtime_note"] = str(exc)
            result = info
        elif args.command == "run-r4d":
            result = run_kraken_r4d(
                workspace, args.dataset_id, args.run_id, Path(args.model),
                split=args.split, text_direction=args.text_direction,
                allow_unverified_kraken=args.allow_unverified_kraken)
        elif args.command == "import-predictions":
            result = import_external_predictions(workspace, args.dataset_id, args.run_id,
                                                 Path(args.file), args.engine_id, args.engine_label)
        elif args.command == "evaluate":
            result = evaluate_run(workspace, args.dataset_id, args.run_id, args.split)
            result = {"report_dir": result["report_dir"], "overall": result["report"]["overall"],
                      "pages": len(result["report"]["pages"]),
                      "skipped": result["report"]["skipped"]}
        else:
            parser.error("פקודה לא מוכרת")
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"שגיאה: {exc}", file=sys.stderr)
        return 2
