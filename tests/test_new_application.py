import json
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from inek_durus import DISPLAY_LABELS, analyze_image, analyze_video, read_preview, roi_from_bounds
from uygulama import Application, PHOTO_MODEL, ROOT, VIDEO_MODEL


def read_data(name):
    return json.loads((ROOT/'evaluation'/name).read_text(encoding='utf-8'))


class TestInternetExamples(unittest.TestCase):
    def test_examples_are_present_and_separate_from_development(self):
        photos = read_data('fresh.json')['samples']
        videos = read_data('clips.json')['samples']
        old_photos = {item['title'] for item in read_data('commons.json')['samples']}
        development_video = {item['source'] for item in read_data('video_training.json')['samples']}
        self.assertFalse(old_photos.intersection(item['title'] for item in photos))
        self.assertFalse(development_video.intersection(item['source'] for item in videos))
        for catalog, kind, extension in ((photos,'photos','.jpg'),(videos,'clips','.mp4')):
            self.assertTrue(catalog)
            for item in catalog:
                self.assertTrue((ROOT/'evaluation'/kind/(item['id']+extension)).is_file(),item['id'])

    def test_photo_prediction_matches_result_shown_in_gallery(self):
        photo = read_data('fresh.json')['samples'][0]
        result = read_data('fresh_results.json')['photos']['samples'][0]
        path = ROOT/'evaluation/photos'/(photo['id']+'.jpg')
        frame = read_preview(path, False)
        prediction, annotated = analyze_image(PHOTO_MODEL, frame, roi_from_bounds(frame, photo['roi']))
        self.assertEqual(result['id'], photo['id'])
        self.assertEqual(prediction, result['prediction'])
        self.assertEqual(annotated.shape, frame.shape)

    def test_new_video_model_processes_a_real_internet_clip(self):
        video = ROOT/'evaluation/clips/V001.mp4'
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'sonuç.mp4'
            counts = analyze_video(VIDEO_MODEL, video, output)
            self.assertEqual(len(counts), len(DISPLAY_LABELS))
            self.assertGreaterEqual(sum(counts), 11)
            self.assertEqual(read_preview(output, True).shape, read_preview(video, True).shape)

    def test_gallery_filters_and_reanalyzes_before_export(self):
        try:
            window = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f'Tk ekranı yok: {error}')
        app = Application(window)
        try:
            window.update()
            self.assertTrue(app.gallery.table.get_children())
            self.assertEqual(app.tabs.index(app.tabs.select()), 0)
            expected = read_data('fresh_results.json')['photos']['wrong']
            app.gallery.filter.set('Hatalı')
            self.assertEqual(len(app.gallery.table.get_children()), expected)
            app.gallery.filter.set('Tümü')
            self.assertIsNotNone(app.gallery.frame)
            with patch('uygulama.filedialog.asksaveasfilename', side_effect=AssertionError('Analizde kayıt diyaloğu açıldı.')):
                app.gallery.open_current()
                end = time.monotonic() + 12
                while app.busy and time.monotonic() < end:
                    window.update()
                    time.sleep(.02)
            self.assertFalse(app.busy)
            self.assertEqual(app.tabs.index(app.tabs.select()), 1)
            self.assertTrue(app.output.is_file())
            self.assertIn('Tahmin', app.preview_title.cget('text'))
            with tempfile.TemporaryDirectory() as folder:
                target = Path(folder)/'test_sonucu.png'
                with patch('uygulama.filedialog.asksaveasfilename', return_value=str(target)):
                    app.save_output()
                self.assertEqual(target.read_bytes(), app.output.read_bytes())
        finally:
            app.destroy()


if __name__ == '__main__':
    unittest.main()
