"""İki modeli daha önce görülmemiş fotoğraf ve video örneklerinde karşılaştırır."""

import json
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from inek_durus import classification_metrics, load_predictor, open_capture, read_preview, roi_from_bounds


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def video_frames(path):
    with tempfile.TemporaryDirectory(prefix='inek-test-') as folder:
        capture = open_capture(path, Path(folder))
        frames = []
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            capture.release()
    if len(frames) < 11:
        raise ValueError(f'Test klibi için en az 11 kare gerekir: {path}')
    return [frames[index] for index in np.linspace(0, len(frames)-1, 11).astype(int)]


def clip_prediction(predictions):
    counts = np.bincount(predictions, minlength=3)
    best = int(np.argmax(counts))
    return best if counts[best]*2 > len(predictions) else 2


def evaluation_row(item, old_guess, proposed, prediction):
    expected = item['class_id']
    if prediction == 2:
        verdict = 'review'
    elif prediction == expected:
        verdict = 'correct'
    else:
        verdict = 'wrong'
    return {'id':item['id'], 'expected':expected, 'previous_model':int(old_guess),
            'proposed':int(proposed), 'prediction':int(prediction), 'verdict':verdict}


def score(rows):
    expected = [row['expected'] for row in rows]
    statuses = Counter(row['verdict'] for row in rows)
    return {'total':len(rows), 'correct':statuses['correct'], 'wrong':statuses['wrong'], 'review':statuses['review'],
            'previous_model':classification_metrics(expected, [row['previous_model'] for row in rows]),
            'new_model_forced':classification_metrics(expected, [row['proposed'] for row in rows]),
            'samples':rows}


def evaluate_photos(items, old, model, directory):
    predictions = []
    for begin in range(0,len(items),16):
        batch = items[begin:begin+16]
        crops = []
        for item in batch:
            photo = read_preview(directory/(item['id']+'.jpg'), False)
            x, y, w, h = roi_from_bounds(photo, item['roi'])
            crops.append(photo[y:y+h,x:x+w])
        baseline = old.classify(crops)[0]
        proposed, decided = model.classify(crops)
        predictions.extend(evaluation_row(*case) for case in zip(batch, baseline, proposed, decided))
    return score(predictions)


def evaluate_videos(items, old, model, directory):
    predictions = []
    for item in items:
        samples = video_frames(directory/(item['id']+'.mp4'))
        baseline = old.classify(samples)[0]
        proposed, decided = model.classify(samples)
        predictions.append(evaluation_row(item, clip_prediction(baseline), clip_prediction(proposed), clip_prediction(decided)))
    return score(predictions)


def main():
    cv2.setNumThreads(4)
    base = Path('evaluation')
    previous_photos = read_json(base/'commons.json')['samples']
    fresh = read_json(base/'fresh.json')
    clips = read_json(base/'clips.json')['samples']
    basis = {row['title'] for row in previous_photos}
    if basis.intersection(item['title'] for item in fresh['samples']):
        raise ValueError('Eğitim ve fotoğraf testi arasında aynı kaynak dosya var.')
    old = load_predictor(Path('outputs/model.xml'))
    model = load_predictor(Path('models/posture.json'))
    photos = evaluate_photos(fresh['samples'], old, model, base/'photos')
    video_model = load_predictor(Path('models/video-posture.json'))
    videos = evaluate_videos(clips, old, video_model, base/'clips')
    report = {'downloaded_photo_candidates':fresh['downloaded_candidates'], 'video_frames_per_clip':11,
              'photos':photos, 'videos':videos}
    (base/'fresh_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for name, stats in (('Fotoğraf',photos),('Klip',videos)):
        print(name, stats['total'], {key:stats[key] for key in ('correct','wrong','review')},
              'eski',round(stats['previous_model']['accuracy']*100,1),
              'yeni',round(stats['new_model_forced']['accuracy']*100,1), flush=True)


if __name__ == '__main__':
    main()
