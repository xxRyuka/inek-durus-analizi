"""HAMK ve önceki internet örnekleriyle duruş sınıflandırıcısını eğitir."""

import json
import random
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from degerlendir import load_photo
from inek_durus import FRAME_NAME, GROUPS, box_crop, classification_metrics, features, save_model
from posture_features import MobileNetFeatures, combine_features, normalized_rows


DEVELOPMENT = Path('evaluation/commons.json')
MODEL_DIR = Path('models')
IMAGE_SIDE = 160


def content(path):
    return json.loads(path.read_text(encoding='utf-8'))


def photo_sample_groups(items):
    authors = defaultdict(list)
    for item in items:
        authors[item['artist'] or item['id']].append(item)
    groups = sorted(authors)
    random.Random(163).shuffle(groups)
    validation = []
    while len(validation) < 20 or min(np.bincount([row['class_id'] for row in validation], minlength=2)) < 7:
        validation.extend(authors.pop(groups.pop()))
    return [item for group in authors.values() for item in group], validation


def barn_items(archive):
    split_for_group = {group: split for split, groups in GROUPS.items() for group in groups}
    per_group = defaultdict(int)
    for name in sorted(archive.namelist()):
        if '/images/' not in name or not name.endswith('.jpg'):
            continue
        group = int(FRAME_NAME.fullmatch(Path(name).name)[1])
        split = split_for_group[group]
        per_group[group] += 1
        if split == 'train' and per_group[group] % 2 == 0:
            continue
        frame = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
        key = name.replace('/images/', '/labels/').removesuffix('.jpg') + '.txt'
        annotation = archive.read(key).decode('utf-8')
        for index, line in enumerate(annotation.splitlines()):
            if not line.strip():
                continue
            label, *numbers = line.split()
            box = tuple(map(float, numbers))
            pad = (0, .08, .18)[(per_group[group] + index) % 3] if split == 'train' else 0
            crop = box_crop(frame, box, pad)
            yield f'barn_{split}', int(label), crop
            if split == 'train' and index % 2 == 0:
                yield f'barn_{split}', int(label), cv2.flip(crop, 1)


def photo_items(items, split):
    cache = Path('data/commons')
    cache.mkdir(parents=True, exist_ok=True)
    for item in items:
        image = load_photo(item, cache)
        x, y, right, bottom = item['roi']
        box = ((x+right)/2, (y+bottom)/2, right-x, bottom-y)
        for margin in (0, .07, .16, .27, .38) if split == 'train' else (0,):
            crop = box_crop(image, box, margin)
            yield f'photo_{split}', item['class_id'], crop
            if split == 'train':
                flipped = cv2.flip(crop, 1)
                yield f'photo_{split}', item['class_id'], flipped
                yield f'photo_{split}', item['class_id'], cv2.convertScaleAbs(crop, alpha=.84, beta=12)
                yield f'photo_{split}', item['class_id'], cv2.convertScaleAbs(flipped, alpha=1.10, beta=-7)


def encode_data(model, photos_train, photos_validation):
    rows = defaultdict(lambda: [[], [], []])
    batch, labels, names = [], [], []

    def flush():
        if not batch:
            return
        deep = model(batch)
        hog = normalized_rows([features(image) for image in batch])
        for index, name in enumerate(names):
            features_deep, features_hog, target = rows[name]
            features_deep.append(deep[index])
            features_hog.append(hog[index])
            target.append(labels[index])
        batch.clear()
        labels.clear()
        names.clear()

    with ZipFile('data/CowAnalysis_Dataset.zip') as archive:
        for source in (barn_items(archive), photo_items(photos_train, 'train'), photo_items(photos_validation, 'validation')):
            for name, label, crop in source:
                if min(crop.shape[:2]) < 4:
                    continue
                batch.append(crop)
                labels.append(label)
                names.append(name)
                if len(batch) == 24:
                    flush()
            flush()
            print({key: len(value[2]) for key, value in rows.items()}, flush=True)
    return {name: (np.asarray(deep), np.asarray(hog), np.asarray(labels, np.int32))
            for name, (deep, hog, labels) in rows.items()}


def train_svm(samples, labels, penalty):
    classifier = cv2.ml.SVM_create()
    classifier.setType(cv2.ml.SVM_C_SVC)
    classifier.setKernel(cv2.ml.SVM_LINEAR)
    classifier.setC(penalty)
    classifier.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 5500, 1e-5))
    classifier.setClassWeights((len(labels)/(2*np.bincount(labels))).astype(np.float32))
    if not classifier.train(samples, cv2.ml.ROW_SAMPLE, labels):
        raise RuntimeError('Duruş modeli eğitilemedi.')
    return classifier


def predict(model, dataset, weight):
    deep, hog, labels = dataset
    x = combine_features(deep, hog, weight)
    predictions = model.predict(x)[1].ravel().astype(np.int32)
    margins = np.abs(model.predict(x, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)[1].ravel())
    return classification_metrics(labels, predictions), margins


def main():
    cv2.setNumThreads(4)
    photos_train, photos_val = photo_sample_groups(content(DEVELOPMENT)['samples'])
    backbone = MODEL_DIR / 'mobilenetv2-features.onnx'
    datasets = encode_data(MobileNetFeatures(backbone, IMAGE_SIDE), photos_train, photos_val)
    training = tuple(np.concatenate((left, right)) for left, right in zip(datasets['barn_train'], datasets['photo_train']))
    best = max_score = None
    trials = []
    for weight, penalty in ((0, 5), (.35, 2), (.35, 8), (.7, 2), (.7, 8)):
        model = train_svm(combine_features(*training[:2], weight), training[2], penalty)
        barn, barn_margin = predict(model, datasets['barn_validation'], weight)
        photo, photo_margin = predict(model, datasets['photo_validation'], weight)
        score = (barn['macro_f1'] + photo['macro_f1']) / 2
        trials.append({'hog_weight':weight,'c':penalty,'barn':barn,'photo':photo,'selection_macro_f1':score})
        print(f'HOG={weight} C={penalty} Ahır={barn["macro_f1"]:.3f} Fotoğraf={photo["macro_f1"]:.3f}', flush=True)
        if max_score is None or score > max_score:
            max_score = score
            margin = float(np.quantile(np.concatenate((barn_margin, np.tile(photo_margin, 30))), .09))
            best = model, weight, penalty, margin
    model, weight, penalty, threshold = best
    save_model(model, MODEL_DIR / 'posture.xml')
    config = {'svm':'posture.xml','backbone':backbone.name,'image_side':IMAGE_SIDE,
              'hog_weight':weight,'review_margin':threshold}
    (MODEL_DIR/'posture.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    report = {'selected':{'c':penalty,**config},'training_samples':{name:len(data[2]) for name,data in datasets.items()},
              'photo_train_ids':[item['id'] for item in photos_train], 'photo_validation_ids':[item['id'] for item in photos_val],
              'trials':trials,'barn_test':predict(model,datasets['barn_test'],weight)[0]}
    (Path('evaluation')/'validation_v2.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Selected',config,flush=True)


if __name__ == '__main__':
    main()
