from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent
ANNOTATOR = ROOT / "kitav_engine" / "evaluation" / "annotate.html"


class OfflineAnnotationToolTests(unittest.TestCase):
    def test_offline_annotator_has_required_local_workflow(self):
        source = ANNOTATOR.read_text(encoding="utf-8")
        self.assertIn('id="imageFile"', source)
        self.assertIn('id="canvas"', source)
        self.assertIn('id="transcript"', source)
        self.assertIn('id="verified"', source)
        self.assertIn('human_verified: true', source)
        self.assertIn('crypto.subtle.digest("SHA-256"', source)
        self.assertIn('bbox: [box.x0, box.y0, box.x1, box.y1]', source)
        self.assertIn('transcriptLines.length === boxes.length', source)
        self.assertIn('text: transcriptLines[index]', source)
        self.assertIn('$("transcript").value = "";', source)
        self.assertIn('$("verified").checked = false;', source)
        self.assertIn('sourceImage = null;', source)
        self.assertIn('type:"application/json;charset=utf-8"', source)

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
