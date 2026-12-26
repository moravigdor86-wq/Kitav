# -*- coding: utf-8 -*-
"""Dataset manifest, annotation files and PAGE XML ingestion."""
from __future__ import annotations

import hashlib
import os
import json
import re
import shutil
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, ImageOps

from .core import validate_annotation

PINKAS = {
    "name": "The Pinkas Dataset",
    "source_url": "https://zenodo.org/records/3569694",
    "reference_url": "https://tc11.cvc.uab.es/datasets/Pinkas_1",
    "license": "CC-BY-4.0",
    "citation": "Irina Rabaev, Berat Kurar-Barakat, Jihad El-Sana. The Pinkas Dataset. ICDAR 2019. DOI: 10.1109/ICDAR.2019.00122_dataset.",
    "language_codes": ["he", "yi"],
    "script": "Hebrew",
    "period": "1500-1800",
    "notes": "30 עמודים; סימוני PAGE ברמת העמוד, השורה והמילה. יש לשמור על חלוקת train/test הרשמית אם היא מופיעה בחבילה.",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file_verified(source: Path, destination: Path) -> str:
    """Copy exact source bytes through a verified temporary file; never publish partial data.

    The source is hashed before and after the copy. The temporary copy is hashed
    before publication. Publishing uses a no-overwrite hard link when supported,
    with an exclusive-create fallback for filesystems that do not support links.
    Any failure removes the temporary or incomplete destination.
    """
    source = Path(source)
    destination = Path(destination)
    if not source.is_file():
        raise FileNotFoundError(source)
    if destination.exists():
        raise FileExistsError(f"יעד ההעתקה כבר קיים: {destination}")
    source_digest_before = sha256_file(source)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".partial", dir=destination.parent
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        shutil.copy2(source, temp_path)
        source_digest_after = sha256_file(source)
        copied_digest = sha256_file(temp_path)
        if source_digest_before != source_digest_after:
            raise OSError("תמונת המקור השתנתה במהלך ההעתקה; העותק לא פורסם")
        if copied_digest != source_digest_before:
            raise OSError("אימות ההעתקה נכשל; SHA-256 של העותק שונה מהמקור")

        try:
            # Atomic and no-overwrite on the same filesystem.
            os.link(temp_path, destination)
        except FileExistsError:
            raise
        except OSError:
            # Some filesystems do not support hard links. O_EXCL still prevents
            # overwriting an existing destination; cleanup handles interruption.
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
            out_fd = os.open(destination, flags, 0o666)
            try:
                with os.fdopen(out_fd, "wb") as out_stream, temp_path.open("rb") as in_stream:
                    shutil.copyfileobj(in_stream, out_stream)
                    out_stream.flush()
                    os.fsync(out_stream.fileno())
                shutil.copystat(temp_path, destination)
                if sha256_file(destination) != source_digest_before:
                    raise OSError("אימות העותק הסופי נכשל")
            except Exception:
                try:
                    destination.unlink()
                except FileNotFoundError:
                    pass
                raise
        return source_digest_before
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def dataset_source_fingerprint(manifest: dict[str, Any]) -> str:
    """Fingerprint source identity, image bytes and split; annotations may be added later."""
    source_rows = [{"id": item.get("id"), "image": item.get("image"),
                    "split": item.get("split"), "sha256": item.get("sha256")}
                   for item in manifest.get("items", [])]
    payload = json.dumps({"dataset_id": manifest.get("dataset_id"), "items": source_rows},
                         ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, data: Any) -> None:
    """Write JSON through a unique same-directory temporary file and atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\\n") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        try:
            temp.unlink()
        except FileNotFoundError:
            pass


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_id(value: str, label: str = "מזהה") -> str:
    if not value or value in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", value):
        raise ValueError(f"{label} חייב להכיל רק אותיות לטיניות, ספרות, נקודה, מקף או קו תחתון (עד 80 תווים)")
    return value


def create_workspace(workspace: Path) -> None:
    for name in ("datasets", "runs", "reports"):
        (workspace / name).mkdir(parents=True, exist_ok=True)
    workspace_readme = workspace / "README_מעבדה.txt"
    if not workspace_readme.exists():
        workspace_readme.write_text(
            "מעבדת חלוקת שורות – סביבת נתונים מקומית\n"
            "datasets: מאגרי תמונות וסימוני אמת\n"
            "runs: תוצאות גולמיות של מנועי חלוקה\n"
            "reports: דוחות הערכה והשוואה\n"
            "דוגמאות לא מסומנות נשמרות תחת datasets ואינן נכללות במדדי אמת.\n\n"
            "אין להכניס מסמך למדד אמת לפני שסומן ונבדק ידנית.\n",
            encoding="utf-8")


def _image_dimensions(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return int(im.width), int(im.height)


def _exif_orientation(path: Path) -> tuple[int, int, int]:
    with Image.open(path) as im:
        raw_width, raw_height = im.size
        orientation = int(im.getexif().get(274, 1) or 1)
    return raw_width, raw_height, orientation


def _orient_point(point: list[float], orientation: int, raw_width: int, raw_height: int) -> list[float]:
    x, y = float(point[0]), float(point[1])
    if orientation == 2:
        return [raw_width - 1 - x, y]
    if orientation == 3:
        return [raw_width - 1 - x, raw_height - 1 - y]
    if orientation == 4:
        return [x, raw_height - 1 - y]
    if orientation == 5:
        return [y, x]
    if orientation == 6:
        return [raw_height - 1 - y, x]
    if orientation == 7:
        return [raw_height - 1 - y, raw_width - 1 - x]
    if orientation == 8:
        return [y, raw_width - 1 - x]
    return [x, y]


def _orient_pagexml_lines(lines: list[dict[str, Any]], orientation: int,
                          raw_width: int, raw_height: int) -> list[dict[str, Any]]:
    if orientation == 1:
        return lines
    oriented = []
    for line in lines:
        item = dict(line)
        item["polygon"] = [_orient_point(point, orientation, raw_width, raw_height)
                           for point in line["polygon"]]
        if isinstance(line.get("baseline"), list):
            item["baseline"] = [_orient_point(point, orientation, raw_width, raw_height)
                                for point in line["baseline"]]
        oriented.append(item)
    return oriented


def _blank_annotation(sample_id: str, image_rel: str, width: int, height: int, digest: str,
                      source: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema_version": "1.0", "sample_id": sample_id,
        "coordinate_space": "source_image_pixels",
        "annotation_status": "unannotated",
        "image": {"path": image_rel, "width": width, "height": height, "sha256": digest},
        "source": source or {},
        "reading_order": "top_to_bottom_then_right_to_left_within_row",
        "lines": [],
    }


def register_image(workspace: Path, dataset_id: str, image_path: Path, sample_id: str,
                   split: str = "unlabelled", source: dict[str, Any] | None = None) -> Path:
    """Copy one image into a dataset without ever replacing an existing sample."""
    _safe_id(dataset_id, "מזהה מאגר")
    if split not in {"train", "validation", "test", "unlabelled", "unspecified"}:
        raise ValueError(f"חלוקת מאגר לא מוכרת: {split}")
    image_path = image_path.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    suffix = image_path.suffix.lower() or ".png"
    if suffix not in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}:
        raise ValueError(f"סוג תמונה אינו נתמך: {suffix}")
    safe_sample_id = re.sub(r"[^\w.-]+", "_", str(sample_id), flags=re.UNICODE).strip("._") or "sample"
    if len(safe_sample_id) > 80:
        raise ValueError("מזהה הדוגמה ארוך מדי; יש להשתמש בעד 80 תווים")

    dataset_dir = workspace / "datasets" / dataset_id
    manifest_path = dataset_dir / "manifest.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {
        "schema_version": "1.0", "dataset_id": dataset_id, "name": dataset_id,
        "license": "user-provided", "source_url": None, "citation": None, "items": []}
    _validate_manifest(manifest)
    if manifest.get("dataset_id") not in {None, dataset_id}:
        raise ValueError("מזהה המאגר בקובץ manifest אינו תואם לתיקייה")
    if any(item.get("id") == safe_sample_id for item in manifest.get("items", [])):
        raise FileExistsError(f"הדוגמה {safe_sample_id} כבר קיימת במאגר; לא בוצעה דריסה")

    images_dir = dataset_dir / "images"
    annotations_dir = dataset_dir / "annotations"
    destination = images_dir / f"{safe_sample_id}{suffix}"
    ann_path = annotations_dir / f"{safe_sample_id}.json"
    if destination.exists() or ann_path.exists():
        raise FileExistsError(f"קובץ של הדוגמה {safe_sample_id} כבר קיים; לא בוצעה דריסה")
    images_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)
    created_paths: list[Path] = []
    try:
        digest = _copy_file_verified(image_path, destination)
        created_paths.append(destination)
        width, height = _image_dimensions(destination)
        rel = destination.relative_to(dataset_dir).as_posix()
        ann = _blank_annotation(safe_sample_id, rel, width, height, digest, source)
        write_json(ann_path, ann)
        created_paths.append(ann_path)
        manifest["dataset_id"] = dataset_id
        manifest.setdefault("items", []).append({"id": safe_sample_id, "image": rel,
            "annotation": f"annotations/{safe_sample_id}.json", "split": split,
            "sha256": digest, "annotation_sha256": sha256_file(ann_path),
            "annotation_status": "unannotated", "line_count": 0})
        write_json(manifest_path, manifest)
        return ann_path
    except Exception:
        # A failed registration must not leave unindexed derived files behind.
        for created in reversed(created_paths):
            try:
                created.unlink()
            except FileNotFoundError:
                pass
        raise


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child(element: ET.Element, name: str) -> ET.Element | None:
    for item in element.iter():
        if item is not element and _local_name(item.tag) == name:
            return item
    return None


def _points(value: str | None) -> list[list[float]]:
    if not value:
        return []
    result = []
    for token in value.strip().split():
        bits = token.split(",")
        if len(bits) != 2:
            continue
        try:
            result.append([float(bits[0]), float(bits[1])])
        except ValueError:
            continue
    return result


def parse_pagexml(xml_path: Path) -> tuple[str | None, int | None, int | None, list[dict[str, Any]]]:
    root = ET.parse(xml_path).getroot()
    page = next((el for el in root.iter() if _local_name(el.tag) == "Page"), None)
    if page is None:
        raise ValueError(f"לא נמצא רכיב Page בקובץ {xml_path.name}")
    image_filename = page.attrib.get("imageFilename")
    try:
        width = int(page.attrib.get("imageWidth", ""))
        height = int(page.attrib.get("imageHeight", ""))
    except ValueError:
        width = height = None
    lines: list[dict[str, Any]] = []
    for line_el in (el for el in page.iter() if _local_name(el.tag) == "TextLine"):
        coords_el = _child(line_el, "Coords")
        if coords_el is None:
            continue
        polygon = _points(coords_el.attrib.get("points"))
        if len(polygon) < 3:
            continue
        baseline_el = _child(line_el, "Baseline")
        baseline = _points(baseline_el.attrib.get("points")) if baseline_el is not None else []
        text_el = _child(line_el, "Unicode")
        text = text_el.text if text_el is not None else None
        line_id = line_el.attrib.get("id") or f"line_{len(lines)+1:04d}"
        lines.append({"id": line_id, "polygon": polygon,
                      "baseline": baseline if len(baseline) >= 2 else None,
                      "text": text, "reading_order": len(lines)})
    return image_filename, width, height, lines


def _load_split_lists(root: Path, train_file: Path | None, test_file: Path | None) -> dict[str, str]:
    result: dict[str, str] = {}
    candidates = []
    if train_file and train_file.is_file():
        candidates.append((train_file, "train"))
    if test_file and test_file.is_file():
        candidates.append((test_file, "test"))
    if not candidates:
        for path in root.rglob("*.txt"):
            lower = path.stem.lower()
            if "train" in lower:
                candidates.append((path, "train"))
            elif "test" in lower:
                candidates.append((path, "test"))
    for path, split in candidates:
        for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            token = line.strip().strip('"\' ,;')
            if not token or token.startswith("#"):
                continue
            name = Path(token.replace("\\", "/")).stem.lower()
            previous = result.get(name)
            if previous is not None and previous != split:
                raise ValueError(f"קובץ חלוקת המאגר מציב את {name} גם ב-{previous} וגם ב-{split}")
            result[name] = split
    return result


def import_pagexml(source: Path, workspace: Path, dataset_id: str,
                   dataset_name: str | None = None, license_name: str = "unknown",
                   citation: str | None = None, source_url: str | None = None,
                   train_file: Path | None = None, test_file: Path | None = None) -> dict[str, Any]:
    """Import PAGE XML and referenced images from a directory or ZIP archive."""
    source = source.resolve()
    temp_context = None
    _safe_id(dataset_id, "מזהה מאגר")
    if source.is_file() and source.suffix.lower() == ".zip":
        temp_context = tempfile.TemporaryDirectory(prefix="kitav_pagexml_")
        root = Path(temp_context.name)
        with zipfile.ZipFile(source) as archive:
            for member in archive.infolist():
                normalized_member = member.filename.replace("\\", "/")
                member_path = PurePosixPath(normalized_member)
                if (member.is_dir() or member_path.is_absolute() or ".." in member_path.parts
                        or (member_path.parts and ":" in member_path.parts[0])
                        or "\x00" in normalized_member):
                    continue
                target = root.joinpath(*member_path.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    elif source.is_dir():
        root = source
    else:
        raise ValueError("המקור חייב להיות תיקייה או ZIP")

    try:
        xml_files = sorted(root.rglob("*.xml"))
        if not xml_files:
            raise FileNotFoundError("לא נמצאו קובצי PAGE XML במקור")
        image_files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in
                       {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}]
        by_name: dict[str, list[Path]] = {}
        for image in image_files:
            by_name.setdefault(image.name.lower(), []).append(image)
            by_name.setdefault(image.stem.lower(), []).append(image)
        split_map = _load_split_lists(root, train_file, test_file)
        dataset_dir = workspace / "datasets" / dataset_id
        if dataset_dir.exists():
            raise FileExistsError(f"תיקיית המאגר {dataset_id} כבר קיימת. כדי לשמור על היסטוריית הניסויים, ייבא אותו תחת מזהה חדש.")
        images_dir, annotations_dir = dataset_dir / "images", dataset_dir / "annotations"
        source_annotations_dir = dataset_dir / "source_annotations"
        images_dir.mkdir(parents=True, exist_ok=True)
        annotations_dir.mkdir(parents=True, exist_ok=True)
        source_annotations_dir.mkdir(parents=True, exist_ok=True)
        items = []
        errors = []
        claimed_sample_ids: set[str] = set()
        for xml_path in xml_files:
            created_paths: list[Path] = []
            try:
                image_name, xml_w, xml_h, lines = parse_pagexml(xml_path)
                image_path = None
                if image_name:
                    image_name = image_name.replace("\\", "/")
                    candidate = (xml_path.parent / image_name).resolve()
                    if candidate.is_file() and root.resolve() in candidate.parents:
                        image_path = candidate
                    if image_path is None:
                        matches = (by_name.get(Path(image_name).name.lower())
                                   or by_name.get(Path(image_name).stem.lower()) or [])
                        unique_matches = {p.resolve() for p in matches}
                        if len(unique_matches) == 1:
                            image_path = next(iter(unique_matches))
                        elif len(unique_matches) > 1:
                            raise ValueError(f"שם תמונה אינו חד-משמעי: {image_name}")
                if image_path is None:
                    matches = {p.resolve() for p in by_name.get(xml_path.stem.lower(), [])}
                    if len(matches) == 1:
                        image_path = next(iter(matches))
                    elif len(matches) > 1:
                        raise ValueError(f"נמצאו כמה תמונות עם שם בסיס {xml_path.stem}")
                if image_path is None:
                    errors.append({"xml": str(xml_path.relative_to(root)), "error": "תמונת המקור לא נמצאה"})
                    continue
                try:
                    image_path.resolve().relative_to(root.resolve())
                except ValueError:
                    raise ValueError("תמונת המקור נמצאת מחוץ לתיקיית המקור")
                relative_xml = xml_path.relative_to(root).with_suffix("").as_posix()
                sample_id = re.sub(r"[^\w.-]+", "_", relative_xml, flags=re.UNICODE).strip("._") or f"page_{len(items)+1}"
                if len(sample_id) > 80:
                    sample_id = sample_id[:80]
                if sample_id in claimed_sample_ids:
                    raise ValueError(f"מזהה דוגמה כפול לאחר נרמול שם הקובץ: {sample_id}")
                claimed_sample_ids.add(sample_id)
                destination = images_dir / f"{sample_id}{image_path.suffix.lower()}"
                if destination.exists() or (annotations_dir / f"{sample_id}.json").exists():
                    raise FileExistsError(f"קובץ של הדוגמה {sample_id} כבר קיים")
                image_digest = _copy_file_verified(image_path, destination)
                created_paths.append(destination)
                width, height = _image_dimensions(destination)
                raw_width, raw_height, orientation = _exif_orientation(destination)
                dim_warning = None
                coordinate_space_source = "raw_image_pixels"
                if xml_w and xml_h:
                    if (xml_w, xml_h) == (raw_width, raw_height):
                        coordinate_space_source = "raw_image_pixels"
                    elif (xml_w, xml_h) == (width, height):
                        coordinate_space_source = "exif_oriented_pixels"
                    else:
                        dim_warning = f"PAGE dimensions {xml_w}x{xml_h} differ from image raw {raw_width}x{raw_height} and oriented {width}x{height}"
                if not dim_warning and coordinate_space_source == "raw_image_pixels" and orientation != 1:
                    lines = _orient_pagexml_lines(lines, orientation, raw_width, raw_height)
                relative_xml = xml_path.relative_to(root)
                xml_copy_path = source_annotations_dir / relative_xml
                xml_copy_path.parent.mkdir(parents=True, exist_ok=True)
                xml_digest = _copy_file_verified(xml_path, xml_copy_path)
                created_paths.append(xml_copy_path)
                xml_copy_rel = xml_copy_path.relative_to(dataset_dir).as_posix()
                annotation = {
                    "schema_version": "1.0", "sample_id": sample_id,
                    "coordinate_space": "source_image_pixels",
                    "annotation_status": "ground_truth" if lines and not dim_warning else "needs_review",
                    "image": {"path": f"images/{destination.name}", "width": width,
                              "height": height, "sha256": image_digest},
                    "source": {"pagexml": xml_copy_rel, "pagexml_sha256": xml_digest,
                               "dataset": dataset_id, "exif_orientation": orientation,
                               "pagexml_coordinate_space": coordinate_space_source},
                    "reading_order": "as_in_pagexml",
                    "lines": lines,
                    "import_warnings": [dim_warning] if dim_warning else [],
                }
                if dim_warning:
                    annotation["annotation_status"] = "needs_review"
                ann_errors = validate_annotation(annotation, width, height)
                annotation["validation_errors"] = ann_errors
                ann_path = annotations_dir / f"{sample_id}.json"
                write_json(ann_path, annotation)
                created_paths.append(ann_path)
                split = split_map.get(xml_path.stem.lower(), split_map.get(image_path.stem.lower(), "unspecified"))
                items.append({"id": sample_id, "image": f"images/{destination.name}",
                              "annotation": f"annotations/{ann_path.name}",
                              "split": split, "sha256": annotation["image"]["sha256"],
                              "annotation_sha256": sha256_file(ann_path),
                              "pagexml": xml_copy_rel, "pagexml_sha256": xml_digest,
                              "annotation_status": annotation["annotation_status"],
                              "line_count": len(lines), "validation_errors": ann_errors})
            except Exception as exc:
                # Roll back only files created for this PAGE entry; retain prior valid pages.
                for created in reversed(created_paths):
                    try:
                        created.unlink()
                    except FileNotFoundError:
                        pass
                errors.append({"xml": str(xml_path.relative_to(root)), "error": str(exc)})
        if not items:
            shutil.rmtree(dataset_dir, ignore_errors=True)
            details = "; ".join(error.get("error", "שגיאה") for error in errors[:5])
            raise ValueError("לא יובאו עמודים תקינים; לא נוצר מאגר ריק. " + details)
        metadata = PINKAS.copy() if dataset_id.lower() == "pinkas" else {}
        manifest = {
            "schema_version": "1.0", "dataset_id": dataset_id,
            "name": dataset_name or metadata.get("name") or dataset_id,
            "source_url": source_url or metadata.get("source_url"),
            "reference_url": metadata.get("reference_url"),
            "license": license_name if license_name != "unknown" else metadata.get("license", "unknown"),
            "citation": citation or metadata.get("citation"),
            "language_codes": metadata.get("language_codes", ["he"]),
            "script": metadata.get("script", "Hebrew"),
            "split_policy": "official_lists_when_available; otherwise unspecified",
            "items": items,
            "import_errors": errors,
        }
        try:
            write_json(dataset_dir / "manifest.json", manifest)
        except Exception:
            # The dataset directory is new and must not survive without its manifest.
            shutil.rmtree(dataset_dir, ignore_errors=True)
            raise
        return {"dataset_dir": str(dataset_dir), "pages_imported": len(items),
                "annotated_lines": sum(x["line_count"] for x in items),
                "items_with_errors": len(errors), "split_counts": {
                    s: sum(1 for x in items if x["split"] == s)
                    for s in sorted({x["split"] for x in items})},
                "errors": errors}
    finally:
        if temp_context is not None:
            temp_context.cleanup()


def _validate_manifest(manifest: dict[str, Any]) -> None:
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "1.0":
        raise ValueError("גרסת manifest אינה נתמכת או שמבנה הקובץ אינו תקין")
    items = manifest.get("items")
    if not isinstance(items, list):
        raise ValueError("manifest.items חייב להיות מערך")
    seen = set()
    allowed_splits = {"train", "validation", "test", "unlabelled", "unspecified"}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("רשומת דוגמה ב-manifest חייבת להיות אובייקט")
        item_id = item.get("id")
        if (not isinstance(item_id, str) or not item_id or item_id in seen
                or item_id in {".", ".."} or not re.fullmatch(r"[\w.-]{1,80}", item_id, flags=re.UNICODE)):
            raise ValueError(f"מזהה דוגמה חסר, לא בטוח או כפול ב-manifest: {item_id}")
        seen.add(item_id)
        if item.get("split") not in allowed_splits:
            raise ValueError(f"חלוקה לא מוכרת עבור {item_id}: {item.get('split')}")
        for hash_field in ("sha256", "annotation_sha256", "pagexml_sha256"):
            digest = item.get(hash_field)
            if digest is not None and (not isinstance(digest, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest)):
                raise ValueError(f"טביעת SHA-256 לא תקינה עבור {item_id}: {hash_field}")
        for field in ("image", "annotation", "pagexml"):
            value = item.get(field)
            if value is None and field == "pagexml":
                continue
            normalized = str(value).replace("\\", "/") if value is not None else ""
            relative = PurePosixPath(normalized)
            if (not normalized or relative.is_absolute() or ".." in relative.parts
                    or (relative.parts and ":" in relative.parts[0]) or "\x00" in normalized):
                raise ValueError(f"נתיב {field} לא בטוח עבור {item_id}")


def load_dataset(workspace: Path, dataset_id: str) -> tuple[Path, dict[str, Any]]:
    _safe_id(dataset_id, "מזהה מאגר")
    dataset_dir = workspace / "datasets" / dataset_id
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"לא נמצא מאגר: {manifest_path}")
    manifest = load_json(manifest_path)
    _validate_manifest(manifest)
    if manifest.get("dataset_id") not in {None, dataset_id}:
        raise ValueError("מזהה המאגר בתוך manifest אינו תואם לשם התיקייה")
    return dataset_dir, manifest


def load_sample(dataset_dir: Path, item: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    image_path = (dataset_dir / item["image"]).resolve()
    annotation_path = (dataset_dir / item["annotation"]).resolve()
    if dataset_dir.resolve() not in image_path.parents or dataset_dir.resolve() not in annotation_path.parents:
        raise ValueError("נתיב קובץ יוצא מתיקיית המאגר")
    if not image_path.is_file() or not annotation_path.is_file():
        raise FileNotFoundError(f"תמונה או סימון חסרים עבור {item.get('id')}")
    annotation = load_json(annotation_path)
    expected_annotation_digest = item.get("annotation_sha256")
    if expected_annotation_digest and sha256_file(annotation_path) != expected_annotation_digest:
        raise ValueError(f"קובץ סימון האמת השתנה ללא אישור עבור {item.get('id')}; יש לאשר אותו מחדש דרך המעבדה")
    if annotation.get("sample_id") != item.get("id"):
        raise ValueError(f"מזהה הסימון אינו תואם למזהה הדוגמה {item.get('id')}")
    if annotation.get("image", {}).get("path") != item.get("image"):
        raise ValueError(f"נתיב התמונה בסימון אינו תואם ל-manifest עבור {item.get('id')}")
    image_digest = sha256_file(image_path)
    expected_digest = item.get("sha256") or annotation.get("image", {}).get("sha256")
    if expected_digest and image_digest != expected_digest:
        raise ValueError(f"SHA-256 של התמונה אינו תואם עבור {item.get('id')}")
    if annotation.get("image", {}).get("sha256") and annotation["image"]["sha256"] != image_digest:
        raise ValueError(f"תמונת הסימון השתנתה מאז יצירתו עבור {item.get('id')}")
    if item.get("pagexml"):
        source_xml = (dataset_dir / item["pagexml"]).resolve()
        if dataset_dir.resolve() not in source_xml.parents or not source_xml.is_file():
            raise ValueError(f"קובץ PAGE XML חסר או מחוץ למאגר עבור {item.get('id')}")
        expected_xml_digest = item.get("pagexml_sha256")
        if expected_xml_digest and sha256_file(source_xml) != expected_xml_digest:
            raise ValueError(f"קובץ PAGE XML השתנה מאז הייבוא עבור {item.get('id')}")
    return image_path, annotation


def approve_annotation(workspace: Path, dataset_id: str, sample_id: str,
                       split: str | None = None) -> dict[str, Any]:
    """Explicitly approve a manually edited annotation as ground truth and update its integrity hash."""
    dataset_dir, manifest = load_dataset(workspace, dataset_id)
    matches = [item for item in manifest.get("items", []) if item.get("id") == sample_id]
    if len(matches) != 1:
        raise FileNotFoundError(f"לא נמצאה דוגמה יחידה בשם {sample_id} במאגר {dataset_id}")
    item = matches[0]
    if split is not None and split not in {"train", "validation", "test", "unlabelled", "unspecified"}:
        raise ValueError(f"חלוקת מאגר לא מוכרת: {split}")
    image_path = (dataset_dir / item["image"]).resolve()
    annotation_path = (dataset_dir / item["annotation"]).resolve()
    if dataset_dir.resolve() not in image_path.parents or dataset_dir.resolve() not in annotation_path.parents:
        raise ValueError("נתיב תמונה או סימון יוצא מתיקיית המאגר")
    if not image_path.is_file() or not annotation_path.is_file():
        raise FileNotFoundError("תמונת המקור או קובץ הסימון חסרים")
    image_digest = sha256_file(image_path)
    if item.get("sha256") and image_digest != item["sha256"]:
        raise ValueError("תמונת המקור השתנתה; אי אפשר לאשר סימון מול תמונה אחרת")
    if item.get("pagexml"):
        pagexml_path = (dataset_dir / item["pagexml"]).resolve()
        if dataset_dir.resolve() not in pagexml_path.parents or not pagexml_path.is_file():
            raise ValueError("קובץ PAGE XML חסר או נמצא מחוץ למאגר")
        if item.get("pagexml_sha256") and sha256_file(pagexml_path) != item["pagexml_sha256"]:
            raise ValueError("קובץ PAGE XML השתנה מאז הייבוא")
    annotation = load_json(annotation_path)
    if annotation.get("sample_id") != sample_id or annotation.get("image", {}).get("path") != item["image"]:
        raise ValueError("מזהה או נתיב התמונה בקובץ הסימון אינם תואמים ל-manifest")
    if annotation.get("image", {}).get("sha256") != image_digest:
        raise ValueError("טביעת התמונה בקובץ הסימון אינה תואמת לתמונה המקורית")
    with Image.open(image_path) as opened:
        image = ImageOps.exif_transpose(opened)
        width, height = image.size
    annotation["annotation_status"] = "ground_truth"
    errors = validate_annotation(annotation, width, height)
    if errors:
        raise ValueError("הסימון אינו תקין ולכן לא אושר: " + "; ".join(errors))
    write_json(annotation_path, annotation)
    item["annotation_status"] = "ground_truth"
    item["line_count"] = len(annotation.get("lines", []))
    item["annotation_sha256"] = sha256_file(annotation_path)
    if split is not None:
        item["split"] = split
    item["sha256"] = image_digest
    write_json(dataset_dir / "manifest.json", manifest)
    return {"dataset_id": dataset_id, "sample_id": sample_id,
            "annotation_status": "ground_truth", "split": item["split"],
            "lines": len(annotation.get("lines", [])),
            "annotation_sha256": item["annotation_sha256"],
            "message": "הסימון נבדק מבנית ואושר. יש להריץ מחדש מנועים לאחר שינוי המאגר."}
