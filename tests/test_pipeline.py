import tempfile
import unittest
from pathlib import Path

from inek_durus import AnalysisCancelled, analyze_image, analyze_video, open_capture, read_preview


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "outputs/model.xml"
EXAMPLES = ROOT / "examples"


class PipelineTest(unittest.TestCase):
    def test_analyzes_photo_using_selected_area(self):
        frame = read_preview(EXAMPLES / "ayakta.mp4", True)
        height, width = frame.shape[:2]
        label, annotated = analyze_image(MODEL, frame, (2, 2, width - 4, height - 4))
        self.assertEqual(label, 1)
        self.assertEqual(annotated.shape, frame.shape)
        self.assertFalse((annotated == frame).all())

    def test_video_output_preserves_frame_count(self):
        events = []
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "duruş sonucu.mp4"
            counts = analyze_video(MODEL, EXAMPLES / "yatiyor.mp4", target,
                                   on_progress=lambda done, total: events.append((done, total)))
            self.assertEqual(counts, [50, 0])
            self.assertEqual(events[-1], (50, 50))
            capture = open_capture(target, Path(folder))
            try:
                decoded = 0
                while capture.read()[0]:
                    decoded += 1
                self.assertEqual(decoded, 50)
            finally:
                capture.release()

    def test_cancellation_preserves_previous_output(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "previous.mp4"
            target.write_bytes(b"original")
            with self.assertRaises(AnalysisCancelled):
                analyze_video(MODEL, EXAMPLES / "ayakta.mp4", target, is_cancelled=lambda: True)
            self.assertEqual(target.read_bytes(), b"original")

    def test_rejects_roi_outside_frame(self):
        frame = read_preview(EXAMPLES / "ayakta.mp4", True)
        with self.assertRaises(ValueError):
            analyze_image(MODEL, frame, (999, 0, 30, 30))


if __name__ == "__main__":
    unittest.main()
