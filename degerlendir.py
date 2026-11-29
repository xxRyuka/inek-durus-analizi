"""Elle etiketlenmiş Wikimedia Commons fotoğraflarında modeli ölçer."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np

from inek_durus import LABELS, box_crop, classification_metrics, features, load_model


def load_photo(item, cache):
    path = cache / f"{item['id']}.jpg"
    if not path.exists():
        agent = "CattlePostureStudy/1.0 (https://github.com/xxRyuka)"
        request = Request(item["media"], headers={"User-Agent": agent})
        with urlopen(request, timeout=30) as response:
            decoded = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError(f"Fotoğraf okunamadı: {item['id']}")
        encoded, jpg = cv2.imencode(".jpg", decoded, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not encoded:
            raise ValueError(f"Fotoğraf önbelleğe yazılamadı: {item['id']}")
        path.write_bytes(jpg.tobytes())
    photo = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        raise ValueError(f"Fotoğraf okunamadı: {path}")
    return photo


def evaluate_commons(model_path, manifest, cache):
    items = manifest["samples"]
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        photos = list(pool.map(lambda item: load_photo(item, cache), items))
    model = load_model(model_path)
    conditions = ("seçili bölge", "geniş bölge", "tam kare")
    rows = {name: [] for name in conditions}
    for item, photo in zip(items, photos):
        left, top, right, bottom = item["roi"]
        box = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
        gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
        regions = (box_crop(gray, box, 0.0), box_crop(gray, box, 0.15), gray)
        for name, region in zip(conditions, regions):
            rows[name].append(features(region))
    labels = [item["class_id"] for item in items]
    predictions = {name: model.predict(np.asarray(rows[name], np.float32))[1].ravel().astype(int).tolist()
                   for name in conditions}
    return {
        "source": manifest["source"],
        "downloaded_candidates": manifest["downloaded_candidates"],
        "evaluated_photos": len(items),
        "scores": {name: classification_metrics(labels, predictions[name]) for name in conditions},
        "samples": [{"id": item["id"], "expected": LABELS[label],
                     "predictions": {name: LABELS[predictions[name][index]] for name in conditions}}
                    for index, (item, label) in enumerate(zip(items, labels))],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("outputs/model.xml"))
    parser.add_argument("--cikti", type=Path, default=Path("evaluation/commons_results.json"))
    args = parser.parse_args()
    manifest = json.loads(Path("evaluation/commons.json").read_text(encoding="utf-8"))
    report = evaluate_commons(args.model, manifest, Path("data/commons"))
    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    args.cikti.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, result in report["scores"].items():
        print(f"{name}: accuracy={result['accuracy']:.3f}, macro F1={result['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
