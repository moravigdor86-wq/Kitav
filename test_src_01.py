# -*- coding: utf-8 -*-
"""SRC-01 preservation and copy-isolation tests. No private samples are used."""
from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from kitav_engine.segmentation_lab import io as io_module
from kitav_engine.segmentation_lab.io import (
    import_pagexml,
    load_sample,
    register_image,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_png(path: Path, size=(64, 40), exif_orientation: int | None = None) -> bytes:
    image = Image.new("RGB", size, (37, 81, 129))
    exif = None
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation
    image.save(path, format="PNG", exif=exif)
    return path.read_bytes()


def create_pagexml(root: Path, stem: str, image_name: str, size=(64, 40)) -> Path:
    xml = root / f"{stem}.xml"
    xml.write_text(
        f'''<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
  <Page imageFilename="{image_name}" imageWidth="{size[0]}" imageHeight="{size[1]}">
    <TextRegion id="r1">
      <TextLine id="l1">
        <Coords points="2,2 60,2 60,30 2,30"/>
        <Baseline points="2,25 60,25"/>
      </TextLine>
    </TextRegion>
  </Page>
</PcGts>''',
        encoding="utf-8",
    )
    return xml


def test_register_image_copies_exact_bytes_and_records_source_hash(tmp_path):
    source = tmp_path / "source.png"
    original = make_png(source)
    original_hash = sha(original)

    workspace = tmp_path / "workspace"
    annotation_path = register_image(workspace, "src01", source, "page_a")
    dataset = workspace / "datasets" / "src01"
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    item = manifest["items"][0]
    copied = dataset / item["image"]

    assert source.read_bytes() == original
    assert copied.read_bytes() == original
    assert sha(source.read_bytes()) == original_hash
    assert item["sha256"] == original_hash
    assert annotation["image"]["sha256"] == original_hash

    loaded_path, loaded_annotation = load_sample(dataset, item)
    assert loaded_path == copied
    assert loaded_annotation["image"]["sha256"] == original_hash


def test_exif_orientation_is_applied_only_to_metadata_not_source_bytes(tmp_path):
    source = tmp_path / "oriented.png"
    original = make_png(source, size=(80, 40), exif_orientation=6)
    original_hash = sha(original)

    annotation_path = register_image(tmp_path / "workspace", "src_exif", source, "oriented")
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    copied = annotation_path.parents[1] / annotation["image"]["path"]

    assert source.read_bytes() == original
    assert copied.read_bytes() == original
    assert sha(copied.read_bytes()) == original_hash
    # Orientation 6 swaps the display dimensions while the stored bytes remain raw.
    assert (annotation["image"]["width"], annotation["image"]["height"]) == (40, 80)
    with Image.open(source) as image:
        assert image.getexif().get(274) == 6


def test_duplicate_sample_refuses_overwrite_and_preserves_all_existing_bytes(tmp_path):
    source = tmp_path / "source.png"
    original = make_png(source)
    workspace = tmp_path / "workspace"
    annotation_path = register_image(workspace, "src_duplicate", source, "same")
    dataset = workspace / "datasets" / "src_duplicate"
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    image_path = dataset / annotation["image"]["path"]
    manifest_path = dataset / "manifest.json"

    old_image = image_path.read_bytes()
    old_annotation = annotation_path.read_bytes()
    old_manifest = manifest_path.read_bytes()

    second_source = tmp_path / "second.png"
    second_original = make_png(second_source, size=(22, 18))
    with pytest.raises(FileExistsError):
        register_image(workspace, "src_duplicate", second_source, "same")

    assert source.read_bytes() == original
    assert second_source.read_bytes() == second_original
    assert image_path.read_bytes() == old_image
    assert annotation_path.read_bytes() == old_annotation
    assert manifest_path.read_bytes() == old_manifest


def test_orphan_destination_is_never_replaced(tmp_path):
    source = tmp_path / "source.png"
    original = make_png(source)
    workspace = tmp_path / "workspace"
    dataset = workspace / "datasets" / "src_orphan"
    images = dataset / "images"
    images.mkdir(parents=True)
    destination = images / "orphan.png"
    sentinel = b"existing-file-must-not-be-replaced"
    destination.write_bytes(sentinel)

    with pytest.raises(FileExistsError):
        register_image(workspace, "src_orphan", source, "orphan")

    assert source.read_bytes() == original
    assert destination.read_bytes() == sentinel


def test_failed_register_copy_does_not_leave_partial_destination(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    original = make_png(source)
    workspace = tmp_path / "workspace"
    partial_destination = workspace / "datasets" / "src_partial" / "images" / "partial.png"

    def interrupted_copy(src, dst):
        Path(dst).write_bytes(Path(src).read_bytes()[:23])
        raise OSError("simulated interrupted copy")

    monkeypatch.setattr(io_module.shutil, "copy2", interrupted_copy)
    with pytest.raises(OSError, match="simulated interrupted copy"):
        register_image(workspace, "src_partial", source, "partial")

    assert source.read_bytes() == original
    # The derived copy must be cleaned up if it was not completely verified.
    assert not partial_destination.exists()


def test_pagexml_import_preserves_source_image_and_xml_bytes(tmp_path):
    source_root = tmp_path / "source_bundle"
    source_root.mkdir()
    image_path = source_root / "page.png"
    image_bytes = make_png(image_path)
    xml_path = create_pagexml(source_root, "page", image_path.name)
    xml_bytes = xml_path.read_bytes()

    result = import_pagexml(source_root, tmp_path / "workspace", "src_pagexml")
    dataset = Path(result["dataset_dir"])
    imported = dataset / "images" / "page.png"
    copied_xml = dataset / "source_annotations" / "page.xml"

    assert result["pages_imported"] == 1
    assert image_path.read_bytes() == image_bytes
    assert xml_path.read_bytes() == xml_bytes
    assert imported.read_bytes() == image_bytes
    assert copied_xml.read_bytes() == xml_bytes


def test_pagexml_interrupted_second_image_copy_does_not_leave_orphan_file(tmp_path, monkeypatch):
    source_root = tmp_path / "source_bundle"
    source_root.mkdir()
    images = {}
    for stem in ("a", "b"):
        path = source_root / f"{stem}.png"
        images[stem] = make_png(path, size=(64, 40))
        create_pagexml(source_root, stem, path.name)
    xml_bytes = {p.name: p.read_bytes() for p in source_root.glob("*.xml")}
    image_bytes = {p.name: p.read_bytes() for p in source_root.glob("*.png")}

    original_copy2 = io_module.shutil.copy2
    calls = {"count": 0}

    def fail_on_second_page_image(src, dst):
        calls["count"] += 1
        # Per sorted PAGE XML: image A, XML A, then image B.
        if calls["count"] == 3:
            Path(dst).write_bytes(Path(src).read_bytes()[:19])
            raise OSError("simulated second-page interruption")
        return original_copy2(src, dst)

    monkeypatch.setattr(io_module.shutil, "copy2", fail_on_second_page_image)
    result = import_pagexml(source_root, tmp_path / "workspace", "src_pagexml_partial")

    dataset = Path(result["dataset_dir"])
    assert result["pages_imported"] == 1
    assert len(result["errors"]) == 1
    assert not (dataset / "images" / "b.png").exists()
    assert (dataset / "images" / "a.png").read_bytes() == image_bytes["a.png"]
    assert {p.name: p.read_bytes() for p in source_root.glob("*.xml")} == xml_bytes
    assert {p.name: p.read_bytes() for p in source_root.glob("*.png")} == image_bytes


def test_analysis_engine_mutating_its_input_cannot_change_stored_source(tmp_path, monkeypatch):
    from kitav_engine.segmentation_lab.runner import run_hybrid_local

    source = tmp_path / "source.png"
    original = make_png(source)
    original_hash = sha(original)
    workspace = tmp_path / "workspace"
    register_image(workspace, "src_runner", source, "page")
    dataset_image = workspace / "datasets" / "src_runner" / "images" / "page.png"
    dataset_bytes = dataset_image.read_bytes()

    fake_package = types.ModuleType("segmentation_lab")
    fake_package.__path__ = []
    fake_hybrid = types.ModuleType("segmentation_lab.hybrid")

    def mutating_segmenter(image):
        # A deliberately hostile in-memory consumer: it changes its input object.
        image.putpixel((0, 0), (255, 0, 0))
        return [], {"synthetic_mutation_probe": True}

    fake_hybrid.segment_page_hybrid = mutating_segmenter
    monkeypatch.setitem(sys.modules, "segmentation_lab", fake_package)
    monkeypatch.setitem(sys.modules, "segmentation_lab.hybrid", fake_hybrid)

    project_root = Path(__file__).resolve().parent / "kitav_engine"
    result = run_hybrid_local(workspace, project_root, "src_runner", "mutating_probe")

    assert result["samples_attempted"] == 1
    assert result["samples_with_errors"] == 0
    assert source.read_bytes() == original
    assert dataset_image.read_bytes() == dataset_bytes
    assert sha(dataset_image.read_bytes()) == original_hash



def test_register_image_rolls_back_if_manifest_write_fails(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    original = make_png(source)
    workspace = tmp_path / "workspace"
    original_write_json = io_module.write_json

    def fail_manifest(path, data):
        if Path(path).name == "manifest.json":
            raise OSError("simulated manifest write failure")
        return original_write_json(path, data)

    monkeypatch.setattr(io_module, "write_json", fail_manifest)
    with pytest.raises(OSError, match="simulated manifest write failure"):
        register_image(workspace, "src_manifest_failure", source, "page")

    dataset = workspace / "datasets" / "src_manifest_failure"
    assert source.read_bytes() == original
    assert not (dataset / "images" / "page.png").exists()
    assert not (dataset / "annotations" / "page.json").exists()
    assert not (dataset / "manifest.json").exists()


def test_pagexml_rolls_back_image_when_xml_copy_fails_and_keeps_other_pages(tmp_path, monkeypatch):
    source_root = tmp_path / "source_bundle"
    source_root.mkdir()
    for stem in ("a", "b"):
        image = source_root / f"{stem}.png"
        make_png(image, size=(64, 40))
        create_pagexml(source_root, stem, image.name)
    original_images = {p.name: p.read_bytes() for p in source_root.glob("*.png")}
    original_xml = {p.name: p.read_bytes() for p in source_root.glob("*.xml")}

    original_copy2 = io_module.shutil.copy2
    calls = {"count": 0}

    def fail_first_xml_copy(src, dst):
        calls["count"] += 1
        # PAGE A image is call 1; its XML is call 2.
        if calls["count"] == 2:
            Path(dst).write_bytes(Path(src).read_bytes()[:17])
            raise OSError("simulated PAGE XML copy failure")
        return original_copy2(src, dst)

    monkeypatch.setattr(io_module.shutil, "copy2", fail_first_xml_copy)
    result = import_pagexml(source_root, tmp_path / "workspace", "src_xml_failure")
    dataset = Path(result["dataset_dir"])

    assert result["pages_imported"] == 1
    assert len(result["errors"]) == 1
    assert not (dataset / "images" / "a.png").exists()
    assert not (dataset / "source_annotations" / "a.xml").exists()
    assert (dataset / "images" / "b.png").read_bytes() == original_images["b.png"]
    assert (dataset / "source_annotations" / "b.xml").read_bytes() == original_xml["b.xml"]
    assert {p.name: p.read_bytes() for p in source_root.glob("*.png")} == original_images
    assert {p.name: p.read_bytes() for p in source_root.glob("*.xml")} == original_xml


def test_pagexml_rolls_back_new_dataset_if_manifest_write_fails(tmp_path, monkeypatch):
    source_root = tmp_path / "source_bundle"
    source_root.mkdir()
    image = source_root / "page.png"
    image_bytes = make_png(image)
    xml = create_pagexml(source_root, "page", image.name)
    xml_bytes = xml.read_bytes()
    original_write_json = io_module.write_json

    def fail_manifest(path, data):
        if Path(path).name == "manifest.json":
            raise OSError("simulated PAGE manifest failure")
        return original_write_json(path, data)

    monkeypatch.setattr(io_module, "write_json", fail_manifest)
    workspace = tmp_path / "workspace"
    with pytest.raises(OSError, match="simulated PAGE manifest failure"):
        import_pagexml(source_root, workspace, "src_page_manifest_failure")

    assert image.read_bytes() == image_bytes
    assert xml.read_bytes() == xml_bytes
    assert not (workspace / "datasets" / "src_page_manifest_failure").exists()
