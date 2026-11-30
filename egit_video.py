"""Kliplerdeki duruşu sınıflandıran OpenCV modelini eğitir."""

import argparse
import json
import random
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from egit_v2 import IMAGE_SIDE, barn_items, train_svm
from inek_durus import classification_metrics, features, save_model
from posture_features import MobileNetFeatures, combine_features, normalized_rows
from yeni_testler import clip_prediction, read_json, video_frames


def encode(model, images):
    deep, hog = [], []
    for begin in range(0, len(images), 24):
        batch = images[begin:begin+24]
        deep.append(model(batch))
        hog.append(normalized_rows([features(image) for image in batch]))
    return np.vstack(deep), np.vstack(hog)


def load_clips(backbone, samples, cache):
    training, labels, validation = [], [], []
    for item in samples:
        frames = video_frames(cache/item['cache'])
        if item['split'] == 'train':
            for frame in frames[::2]:
                training.extend((frame, cv2.flip(frame, 1), cv2.convertScaleAbs(frame, alpha=.84, beta=12)))
                labels.extend([item['class_id']]*3)
        else:
            validation.append((*encode(backbone, frames), item['class_id']))
    return (*encode(backbone, training), np.asarray(labels, np.int32)), validation


def load_barn(backbone):
    rng = random.Random(59)
    frames = {'barn_train': [], 'barn_validation': []}
    labels = {'barn_train': [], 'barn_validation': []}
    with ZipFile('data/CowAnalysis_Dataset.zip') as archive:
        for split, label, frame in barn_items(archive):
            if split in frames and rng.random() < (.18 if split == 'barn_train' else .27):
                frames[split].append(frame.copy())
                labels[split].append(label)
    return [(*encode(backbone, frames[name]), np.asarray(labels[name], np.int32)) for name in frames]


def infer(model, data, weight):
    rows = combine_features(*data[:2], weight)
    predicted = model.predict(rows)[1].ravel().astype(np.int32)
    return predicted, np.abs(model.predict(rows, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)[1].ravel())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video-arsivi', type=Path, help='İsteğe bağlı CattleBehaviours6 ZIP dosyası.')
    args = parser.parse_args()
    cv2.setNumThreads(4)
    source = Path('evaluation')
    samples = read_json(source/'video_training.json')['samples']
    reserved = {item['source'] for item in read_json(source/'clips.json')['samples']}
    if reserved.intersection(item['source'] for item in samples):
        raise ValueError('Video eğitim ve test setlerinde aynı klip var.')
    model_dir = Path('models')
    backbone_path = model_dir/'mobilenetv2-features.onnx'
    cache = Path('data/video-development')
    cache.mkdir(parents=True, exist_ok=True)
    if args.video_arsivi:
        with ZipFile(args.video_arsivi) as archive:
            for sample in samples:
                (cache/sample['cache']).write_bytes(archive.read('CattleBehaviours6/'+sample['source']))
    backbone = MobileNetFeatures(backbone_path, IMAGE_SIDE)
    clips_train, clips_val = load_clips(backbone, samples, cache)
    print(f'{len(clips_train[2])} eğitim, {len(clips_val)} doğrulama klibinden özellikler hazır.', flush=True)
    barn_train, barn_val = load_barn(backbone)
    print(f'HAMK desteği {len(barn_train[2])} eğitim kırpımı.', flush=True)
    merged = tuple(np.concatenate(pair) for pair in zip(clips_train, barn_train))
    candidates = []
    best = None
    validation_labels = [case[2] for case in clips_val]
    for dataset, rows in (('clips', clips_train), ('clips_and_barn', merged)):
        for hog_weight, penalty in ((.0, 5), (.35, 4), (.7, 4), (.7, 12)):
            model = train_svm(combine_features(*rows[:2], hog_weight), rows[2], penalty)
            frame_predictions, distances = zip(*(infer(model, case, hog_weight) for case in clips_val))
            clip_result = classification_metrics(validation_labels, [clip_prediction(votes) for votes in frame_predictions])
            barn_result = classification_metrics(barn_val[2], infer(model, barn_val, hog_weight)[0])
            score = .75 * clip_result['macro_f1'] + .25 * barn_result['macro_f1']
            trial = {'dataset':dataset,'hog_weight':hog_weight,'c':penalty,
                     'clips':clip_result,'barn':barn_result,'selection_macro_f1':score}
            candidates.append(trial)
            print(dataset, hog_weight, penalty, f'video={clip_result["macro_f1"]:.3f}',
                  f'barn={barn_result["macro_f1"]:.3f}',flush=True)
            if best is None or score>best[0]:
                threshold = float(np.quantile(np.concatenate(distances), .06))
                best = score, model, trial, threshold
    _, classifier, selected, threshold = best
    save_model(classifier, model_dir/'video-posture.xml')
    config = {'svm':'video-posture.xml','backbone':backbone_path.name,'image_side':IMAGE_SIDE,
              'hog_weight':selected['hog_weight'],'review_margin':threshold}
    (model_dir/'video-posture.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    report = {'selected':selected, 'review_margin':threshold, 'trials':candidates,
              'video_train_clips':sum(item['split']=='train' for item in samples), 'video_validation_clips':len(clips_val)}
    (source/'validation_video.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
