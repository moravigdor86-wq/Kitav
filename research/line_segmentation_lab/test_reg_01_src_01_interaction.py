# -*- coding: utf-8 -*-
"""Pairwise REG-01 + SRC-01 interaction test.

This research-only test exercises the real source-registration path, derives
an immutable analysis mask from the registered copy, and confirms that region
detection cannot mutate the original source, stored source, or its manifest.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from kitav_engine.segmentation_lab.io import load_sample, register_image, sha256_file
from research.line_segmentation_lab.test_reg_01_regions import _two_columns
from research.line_segmentation_lab.reg_01_regions import detect_page_regions


def test_reg01_runs_on_src01_registered_copy_without_changing_source_or_manifest(tmp_path):
    ink_mask = _two_columns()
    source_pixels = np.where(ink_mask > 0, 0, 255).astype(np.uint8)
    source_image = Image.fromarray(source_pixels, mode="L")
    source_path = tmp_path / "two_columns_source.png"
    source_image.save(source_path, format="PNG")

    original_source_bytes = source_path.read_bytes()
    original_source_hash = hashlib.sha256(original_source_bytes).hexdigest()
    workspace = tmp_path / "workspace"
    annotation_path = register_image(
        workspace, "reg01_src01_pair", source_path, "two_columns",
    )
    dataset_dir = workspace / "datasets" / "reg01_src01_pair"
    manifest_path = dataset_dir / "manifest.json"
    manifest_before = manifest_path.read_bytes()
    annotation_before = annotation_path.read_bytes()
    manifest = json.loads(manifest_before.decode("utf-8"))
    item = manifest["items"][0]

    stored_path, annotation = load_sample(dataset_dir, item)
    stored_bytes_before = stored_path.read_bytes()
    stored_hash_before = sha256_file(stored_path)
    assert stored_hash_before == original_source_hash

    with Image.open(stored_path) as opened:
        analysis_mask = (np.asarray(opened.convert("L")) < 128).astype(np.uint8)
    analysis_mask.setflags(write=False)
    result = detect_page_regions(analysis_mask, glyph_height_px=22)

    assert result["status"] == "split_detected"
    assert result["source_preserved"] is True
    assert analysis_mask.flags.writeable is False
    assert source_path.read_bytes() == original_source_bytes
    assert hashlib.sha256(source_path.read_bytes()).hexdigest() == original_source_hash
    assert stored_path.read_bytes() == stored_bytes_before
    assert sha256_file(stored_path) == stored_hash_before
    assert manifest_path.read_bytes() == manifest_before
    assert annotation_path.read_bytes() == annotation_before
    assert annotation["image"]["sha256"] == original_source_hash
    assert result["source_ink_pixels"] == result["assigned_ink_pixels"]
