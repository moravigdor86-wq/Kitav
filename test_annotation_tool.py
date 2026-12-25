from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
ANNOTATOR = ROOT / "kitav_engine" / "evaluation" / "annotate.html"


class OfflineAnnotationToolTests(unittest.TestCase):
    def test_offline_annotator_has_required_local_workflow(self):
        source = ANNOTATOR.read_text(encoding="utf-8")
        self.assertIn('id="imageFile"', source)
        self.assertIn('id="resultsFile"', source)
        self.assertIn('payload.sample', source)
        self.assertIn('sample.width', source)
        self.assertIn('sample.height', source)
        self.assertIn('dimensionMismatch', source)
        self.assertIn('expected_dimensions_from_lab', source)
        self.assertIn('id="resultsFile"', source)
        self.assertIn('const sample = payload && typeof payload.sample === "object" ? payload.sample : null;', source)
        self.assertIn('sample.width', source)
        self.assertIn('sample.height', source)
        self.assertIn('updateSourceValidation()', source)
        self.assertIn('SHA-256 והממדים של התמונה תואמים לדוח KITAV.', source)
        self.assertIn('הדפדפן אינו מאפשר חישוב SHA-256 מקומי', source)
        self.assertIn('דוח ההרצה הוסר.', source)
        self.assertIn('id="canvas"', source)
        self.assertIn('id="zoomRange"', source)
        self.assertIn('id="zoomIn"', source)
        self.assertIn('id="zoomOut"', source)
        self.assertIn('min="0.5" max="4" step="0.1"', source)
        self.assertIn("function applyCanvasZoom()", source)
        self.assertIn("Math.min(4,", source)
        self.assertIn("overflow:auto", source)
        self.assertIn("clientX - rect.left", source)
        self.assertIn('id="transcript"', source)
        self.assertIn('id="verified"', source)
        self.assertIn('id="lineList"', source)
        self.assertIn('function moveBox(index, delta)', source)
        self.assertIn('function removeBox(index)', source)
        self.assertIn('let selectedBoxIndex = -1;', source)
        self.assertIn('function selectBox(index)', source)
        self.assertIn('function handleCanvasKeydown(event)', source)
        self.assertIn('canvas.addEventListener("keydown", handleCanvasKeydown)', source)
        self.assertIn('canvas.focus();', source)
        self.assertIn('tabindex="0"', source)
        self.assertIn('event.key === "Delete"', source)
        self.assertIn('event.key === "Escape"', source)
        self.assertIn('Alt+Shift+חץ לצמצום', source)
        self.assertIn('moveBox(index, -1)', source)
        self.assertIn('moveBox(index, 1)', source)
        self.assertIn('reading_order: index', source)
        self.assertIn('human_verified: true', source)
        self.assertIn('crypto.subtle.digest("SHA-256"', source)
        self.assertIn('bbox: [box.x0, box.y0, box.x1, box.y1]', source)
        self.assertIn('transcriptLines.length === boxes.length', source)
        self.assertIn('text: transcriptLines[index]', source)
        self.assertIn('$("transcript").value = "";', source)
        self.assertIn('$("verified").checked = false;', source)
        self.assertIn('sourceImage = null;', source)
        self.assertIn('let imageLoadToken = 0;', source)
        self.assertGreaterEqual(source.count('if (loadToken !== imageLoadToken)'), 3)
        self.assertIn('updateSaveState();', source)
        self.assertIn('transcriptLines.every(line => line.trim().length > 0)', source)
        self.assertIn('type:"application/json;charset=utf-8"', source)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_inline_javascript_has_valid_syntax(self):
        source = ANNOTATOR.read_text(encoding="utf-8")
        scripts = re.findall(r"<script>(.*?)</script>", source, flags=re.DOTALL)
        self.assertEqual(len(scripts), 1)
        with tempfile.TemporaryDirectory() as temporary:
            script_path = Path(temporary) / "annotator.js"
            script_path.write_text(scripts[0], encoding="utf-8")
            completed = subprocess.run(
                [shutil.which("node"), "--check", str(script_path)],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
        self.assertEqual(
            completed.returncode, 0,
            msg=completed.stderr or completed.stdout or "Node reported invalid JavaScript syntax",
        )

    def test_annotator_does_not_call_remote_network_apis(self):
        source = ANNOTATOR.read_text(encoding="utf-8").lower()
        self.assertNotIn("fetch(", source)
        self.assertNotIn("xmlhttprequest", source)
        self.assertNotIn("websocket", source)
        self.assertNotIn("<iframe", source)
        self.assertNotIn("http://", source)
        self.assertNotIn("https://", source)


if __name__ == "__main__":
    unittest.main()
