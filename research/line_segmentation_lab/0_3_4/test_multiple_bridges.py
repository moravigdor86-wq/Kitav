#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import importlib.util
from pathlib import Path
import unittest
import cv2

def _load_local_module(module_name: str, file_name: str):
    path = Path(__file__).with_name(file_name)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load local lab module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# These versioned research folders intentionally contain files with repeated
# basenames. Load this version by absolute file path to avoid pytest importing
# the same short module name from the preceding lab version.
_bridges = _load_local_module("kitav_lab_034_physical_bridge_cases", "physical_bridge_cases.py")
_tracks = _load_local_module("kitav_lab_034_merged_component_tracks", "merged_component_tracks.py")
make_multi_bridge_rows_mask = _bridges.make_multi_bridge_rows_mask
make_single_line_loops_mask = _bridges.make_single_line_loops_mask
split_merged_component_tracks = _tracks.split_merged_component_tracks

from sequence_core import flag_path_conflicts


class TestMultiBridgeRows(unittest.TestCase):
    def _groups(self, mask, glyph_h):
        anchors, diag = split_merged_component_tracks(mask, glyph_h)
        tids = sorted({a["track_id"] for a in anchors})
        groups = []
        for tid in tids:
            groups.append(sorted(
                [{"x": a["x"], "y": a["y"], "shape_id": a["shape_id"]}
                 for a in anchors if a["track_id"] == tid],
                key=lambda n: n["x"], reverse=True))
        return anchors, diag, groups

    def test_two_rows_with_multiple_bridge_strokes_remain_two_tracks(self):
        c = make_multi_bridge_rows_mask((100,), (280, 650, 990), 3)
        self.assertEqual(cv2.connectedComponentsWithStats((c["mask"] > 0).astype("uint8"), 8)[0] - 1, 1)
        anchors, diag, groups = self._groups(c["mask"], c["glyph_h"])
        self.assertEqual(len(groups), 2)
        self.assertEqual([len(x) for x in groups], [44, 44])
        review, conflicts = flag_path_conflicts(groups, c["glyph_h"])
        self.assertEqual(review, set())
        self.assertEqual(conflicts, [])

    def test_three_rows_with_multiple_bridges_remain_three_tracks(self):
        c = make_multi_bridge_rows_mask((95, 95), (300, 600, 900), 4)
        self.assertEqual(cv2.connectedComponentsWithStats((c["mask"] > 0).astype("uint8"), 8)[0] - 1, 1)
        anchors, diag, groups = self._groups(c["mask"], c["glyph_h"])
        self.assertEqual(len(groups), 3)
        self.assertEqual([len(x) for x in groups], [44, 44, 44])
        review, conflicts = flag_path_conflicts(groups, c["glyph_h"])
        self.assertEqual(review, set())
        self.assertEqual(conflicts, [])

    def test_single_line_with_strong_loops_is_not_split(self):
        for amplitude in (38, 55):
            anchors, diag = split_merged_component_tracks(make_single_line_loops_mask(amplitude)["mask"], 24)
            self.assertEqual(diag["split_components"], 0)
            self.assertEqual(anchors, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
