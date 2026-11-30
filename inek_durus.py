"""Sabit bir görüntü bölgesindeki ineğin duruşunu OpenCV ile sınıflandırır."""

import argparse
import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter, deque
from pathlib import Path
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from posture_features import MobileNetFeatures, combine_features, normalized_rows


LABELS = ("Yatıyor", "Ayakta")
DISPLAY_LABELS = (*LABELS, "Kontrol gerekli")
VIDEO_LABELS = ("Yatiyor", "Ayakta", "Kontrol gerekli")
GROUPS = {
    "train": (1, 3, 4, 6, 7, 8, 9),
    "validation": (5, 10),
    "test": (2, 11),
}
FRAME_NAME = re.compile(r"BarnCam-01-(\d+)_frame_\d+_.*\.jpg")
SIDE = 64
HOG = cv2.HOGDescriptor((SIDE, SIDE), (16, 16), (8, 8), (8, 8), 9)


def features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape
    scale = SIDE / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, size, interpolation=interpolation)
    left, extra_x = divmod(SIDE - size[0], 2)
    top, extra_y = divmod(SIDE - size[1], 2)
    square = cv2.copyMakeBorder(
        resized, top, top + extra_y, left, left + extra_x, cv2.BORDER_REPLICATE
    )
    return HOG.compute(square).ravel()


def box_crop(image, box, margin):
    center_x, center_y, box_width, box_height = box
    height, width = image.shape[:2]
    half_width = box_width * (0.5 + margin)
    half_height = box_height * (0.5 + margin)
    left = max(0, math.floor((center_x - half_width) * width))
    right = min(width, math.ceil((center_x + half_width) * width))
    top = max(0, math.floor((center_y - half_height) * height))
    bottom = min(height, math.ceil((center_y + half_height) * height))
    if right <= left or bottom <= top:
        raise ValueError(f"Geçersiz kutu: {box}")
    return image[top:bottom, left:right]


def load_data(archive_path):
    split_for_group = {group: split for split, groups in GROUPS.items() for group in groups}
    rows = {split: [] for split in GROUPS}
    targets = {split: [] for split in GROUPS}
    frame_counts = dict.fromkeys(GROUPS, 0)
    with ZipFile(archive_path) as archive:
        images = sorted(
            name for name in archive.namelist() if "/images/" in name and name.endswith(".jpg")
        )
        for name in images:
            match = FRAME_NAME.fullmatch(Path(name).name)
            if not match or int(match[1]) not in split_for_group:
                raise ValueError(f"Kaynak kaydı tanınamadı: {name}")
            split = split_for_group[int(match[1])]
            frame_counts[split] += 1
            image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Görüntü açılamadı: {name}")
            annotation = name.replace("/images/", "/labels/").removesuffix(".jpg") + ".txt"
            for line in archive.read(annotation).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                label, *coordinates = line.split()
                class_id = int(label)
                box = tuple(map(float, coordinates))
                if class_id not in (0, 1) or len(box) != 4 or not all(0 <= v <= 1 for v in box):
                    raise ValueError(f"Geçersiz etiket: {annotation}: {line}")
                crop = box_crop(image, box, 0.0)
                rows[split].append(features(crop))
                targets[split].append(class_id)
                if split == "train":
                    wider_crop = box_crop(image, box, 0.12)
                    rows[split].extend((features(cv2.flip(crop, 1)), features(wider_crop)))
                    targets[split].extend((class_id, class_id))

    datasets = {}
    for split in GROUPS:
        if set(targets[split]) != {0, 1}:
            raise ValueError(f"{split} kümesinde iki duruş da bulunmalı.")
        datasets[split] = (
            np.asarray(rows[split], dtype=np.float32),
            np.asarray(targets[split], dtype=np.int32),
        )
    return datasets, frame_counts


def train_svm(samples, labels, penalty):
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(penalty)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 2000, 1e-5))
    svm.setClassWeights((len(labels) / (2 * np.bincount(labels))).astype(np.float32))
    if not svm.train(samples, cv2.ml.ROW_SAMPLE, labels):
        raise RuntimeError("SVM eğitilemedi.")
    return svm


def evaluate(svm, dataset):
    samples, labels = dataset
    predictions = svm.predict(samples)[1].ravel().astype(np.int32)
    return classification_metrics(labels, predictions)


def classification_metrics(labels, predictions):
    labels = np.asarray(labels, np.int32)
    predictions = np.asarray(predictions, np.int32)
    matrix = np.bincount(2 * labels + predictions, minlength=4).reshape(2, 2)
    class_scores = {}
    for index, label in enumerate(LABELS):
        correct = int(matrix[index, index])
        predicted = int(matrix[:, index].sum())
        actual = int(matrix[index].sum())
        class_scores[label] = {
            "precision": correct / predicted if predicted else 0.0,
            "recall": correct / actual if actual else 0.0,
            "f1": 2 * correct / (actual + predicted) if actual + predicted else 0.0,
            "support": actual,
        }
    return {
        "accuracy": float(np.trace(matrix) / len(labels)),
        "macro_f1": sum(score["f1"] for score in class_scores.values()) / len(LABELS),
        "class_scores": class_scores,
        "confusion_matrix": matrix.tolist(),
    }


def save_model(svm, output_path):
    with tempfile.TemporaryDirectory(prefix="inek-model-") as work_dir:
        model_file = Path(work_dir) / "model.xml"
        svm.save(str(model_file))
        document = ElementTree.parse(model_file)
        classifier = document.getroot()[0]
        # Doğrusal SVM tahmin için sıkıştırılmış destek vektörünü kullanır.
        for tag in ("uncompressed_sv_total", "uncompressed_support_vectors"):
            node = classifier.find(tag)
            if node is not None:
                classifier.remove(node)
        document.write(output_path, encoding="utf-8", xml_declaration=True)


def train(archive, output_dir):
    datasets, frame_counts = load_data(archive)
    candidates = {}
    best_model, best_penalty, best_score = None, None, -1.0
    for penalty in (0.01, 0.05, 0.1, 0.15, 0.3, 1.0):
        model = train_svm(*datasets["train"], penalty)
        score = evaluate(model, datasets["validation"])["macro_f1"]
        candidates[penalty] = score
        print(f"C={penalty:g}, doğrulama macro F1={score:.3f}", flush=True)
        if score > best_score:
            best_model, best_penalty, best_score = model, penalty, score

    report = {
        "dataset_doi": "10.5281/zenodo.20426189",
        "opencv_version": cv2.__version__,
        "label_order": LABELS,
        "record_groups": {
            split: [f"BarnCam-01-{group:02d}" for group in groups] for split, groups in GROUPS.items()
        },
        "image_counts": frame_counts,
        "train_original_boxes": len(datasets["train"][1]) // 3,
        "train_samples_with_augmentation": len(datasets["train"][1]),
        "validation_macro_f1_by_c": candidates,
        "selected_c": best_penalty,
        "test": evaluate(best_model, datasets["test"]),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    save_model(best_model, output_dir / "model.xml")
    (output_dir / "sonuclar.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Test macro F1={report['test']['macro_f1']:.3f}. Çıktı: {output_dir}")


def draw_prediction(frame, roi, class_id):
    left, top, width, height = roi
    color = ((222, 156, 57), (73, 205, 112), (83, 181, 255))[class_id]
    cv2.rectangle(frame, (left, top), (left + width - 1, top + height - 1), color, 2)
    font_size = max(0.48, min(1.0, frame.shape[1] / 800))
    label = VIDEO_LABELS[class_id]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_size, 1)
    x = max(0, min(left, frame.shape[1] - text_width - 16))
    y = max(0, top - text_height - baseline - 12)
    cv2.rectangle(frame, (x, y), (x + text_width + 16, y + text_height + baseline + 12), (24, 24, 24), -1)
    cv2.putText(frame, label, (x + 8, y + text_height + 5), font, font_size, color, 1, cv2.LINE_AA)


class AnalysisCancelled(Exception):
    """Kullanıcı devam eden video analizini durdurdu."""


def read_svm(path):
    storage = cv2.FileStorage(path.read_text(encoding="utf-8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    try:
        model = cv2.ml.SVM_create()
        model.read(storage.getFirstTopLevelNode())
        if not model.isTrained():
            raise ValueError("Eğitilmiş duruş modeli okunamadı.")
        return model
    finally:
        storage.release()


def load_model(path):
    model = read_svm(path)
    if model.getVarCount() != HOG.getDescriptorSize():
        raise ValueError("HOG/SVM modelinin özellik boyutu uyuşmuyor.")
    return model


class PosturePredictor:
    def __init__(self, svm, backbone=None, hog_weight=0, review_margin=0):
        self.svm = svm
        self.backbone = backbone
        self.hog_weight = hog_weight
        self.review_margin = review_margin

    def classify(self, crops):
        hog = np.asarray([features(image) for image in crops], dtype=np.float32)
        rows = hog
        if self.backbone is not None:
            rows = combine_features(self.backbone(crops), normalized_rows(hog), self.hog_weight)
        forced = self.svm.predict(rows)[1].ravel().astype(np.int32)
        if self.review_margin == 0:
            return forced, forced.copy()
        distance = np.abs(self.svm.predict(rows, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)[1].ravel())
        return forced, np.where(distance < self.review_margin, 2, forced)


def load_predictor(path):
    if path.suffix.lower() != '.json':
        return PosturePredictor(load_model(path))
    config = json.loads(path.read_text(encoding='utf-8'))
    svm = read_svm(path.parent / config['svm'])
    backbone = MobileNetFeatures(path.parent / config['backbone'], config['image_side'])
    return PosturePredictor(svm, backbone, config['hog_weight'], config['review_margin'])


def open_capture(path, work_dir):
    capture = cv2.VideoCapture(str(path))
    if capture.isOpened() or str(path).isascii():
        return capture
    capture.release()
    local_input = work_dir / f"input{path.suffix}"
    shutil.copyfile(path, local_input)
    return cv2.VideoCapture(str(local_input))


def read_preview(path, is_video):
    if is_video:
        with tempfile.TemporaryDirectory(prefix="inek-onizleme-") as work_dir:
            capture = open_capture(path, Path(work_dir))
            try:
                _, frame = capture.read()
            finally:
                capture.release()
    else:
        frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Dosya açılamadı: {path.name}")
    return frame


def checked_roi(frame, roi):
    frame_height, frame_width = frame.shape[:2]
    left, top, width, height = roi if roi is not None else (0, 0, frame_width, frame_height)
    if (
        min(left, top) < 0 or min(width, height) < 8
        or left + width > frame_width or top + height > frame_height
    ):
        raise ValueError("Analiz bölgesi en az 8×8 piksel olmalı ve görüntü içinde kalmalı.")
    return left, top, width, height


def roi_from_bounds(frame, bounds):
    if bounds is None:
        return None
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bounds
    x, y = round(x1 * width), round(y1 * height)
    return checked_roi(frame, (x, y, round(x2 * width)-x, round(y2 * height)-y))


def predict_roi(model, frame, roi):
    left, top, width, height = roi
    crop = frame[top:top + height, left:left + width]
    return int(model.classify([crop])[1][0])


def analyze_image(model_path, frame, roi=None):
    roi = checked_roi(frame, roi)
    class_id = predict_roi(load_predictor(model_path), frame, roi)
    annotated = frame.copy()
    draw_prediction(annotated, roi, class_id)
    return class_id, annotated


def open_video_writer(path, fps, size):
    if os.name == "nt":
        writer = cv2.VideoWriter(str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def analyze_video(
    model_path, input_path, output_path, roi=None, select_roi=False, smooth=5,
    *, on_progress=None, is_cancelled=None,
):
    if output_path.suffix.lower() != ".mp4" or output_path.resolve() == input_path.resolve():
        raise ValueError("Girdi videosundan farklı bir .mp4 çıktı yolu verin.")
    if not input_path.is_file():
        raise ValueError(f"Girdi videosu bulunamadı: {input_path}")
    if smooth < 1:
        raise ValueError("Çoğunluk filtresinin penceresi en az bir kare olmalı.")

    with tempfile.TemporaryDirectory(prefix="inek-video-") as work_dir:
        work_dir = Path(work_dir)
        model = load_predictor(model_path)
        capture = open_capture(input_path, work_dir)

        writer = None
        result = work_dir / "result.mp4"
        counts = [0, 0, 0] if model.review_margin else [0, 0]
        try:
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Video açılamadı: {input_path}")
            frame_height, frame_width = frame.shape[:2]
            if select_roi:
                window = "Inegin yer aldigi bolgeyi secin"
                cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                scale = min(1, 1200 / frame_width, 800 / frame_height)
                try:
                    cv2.resizeWindow(window, round(frame_width * scale), round(frame_height * scale))
                    roi = tuple(cv2.selectROI(window, frame, showCrosshair=True, fromCenter=False))
                finally:
                    cv2.destroyWindow(window)
                if roi[2:] == (0, 0):
                    raise ValueError("Bölge seçimi iptal edildi.")
            roi = checked_roi(frame, roi)
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("Girdi videosunun kare hızı okunamadı.")
            output_width = frame_width + frame_width % 2
            output_height = frame_height + frame_height % 2
            writer = open_video_writer(result, fps, (output_width, output_height))
            if not writer.isOpened():
                raise ValueError("MP4 çıktı dosyası açılamadı.")
            history = deque(maxlen=smooth)
            reported_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            total = int(reported_frames) if math.isfinite(reported_frames) and reported_frames > 0 else 0
            frame_number = 0
            while ok:
                if is_cancelled and is_cancelled():
                    raise AnalysisCancelled()
                if frame.shape[:2] != (frame_height, frame_width):
                    raise ValueError("Videonun kare boyutları işlem sırasında değişti.")
                class_id = predict_roi(model, frame, roi)
                history.append(class_id)
                majority, votes = Counter(history).most_common(1)[0]
                if class_id < 2 and majority < 2 and votes * 2 > len(history):
                    class_id = majority
                draw_prediction(frame, roi, class_id)
                if frame_width != output_width or frame_height != output_height:
                    frame = cv2.copyMakeBorder(
                        frame, 0, output_height - frame_height, 0, output_width - frame_width,
                        cv2.BORDER_REPLICATE,
                    )
                writer.write(frame)
                counts[class_id] += 1
                frame_number += 1
                if on_progress and (frame_number == 1 or frame_number % 10 == 0):
                    on_progress(frame_number, total)
                ok, frame = capture.read()
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        if is_cancelled and is_cancelled():
            raise AnalysisCancelled()
        if on_progress:
            on_progress(frame_number, frame_number)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Aynı dizinde tamamlanan kopyayı tek işlemle çıktı adına taşı.
        with tempfile.NamedTemporaryFile(dir=output_path.parent, suffix=".mp4", delete=False) as staging:
            staged = Path(staging.name)
        try:
            shutil.copyfile(result, staged)
            staged.replace(output_path)
        finally:
            staged.unlink(missing_ok=True)
    return counts


def main():
    cv2.setNumThreads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("egit", help="HAMK arşivinden modeli eğit ve test et.")
    training.add_argument("--veri", type=Path, default=Path("data/CowAnalysis_Dataset.zip"))
    training.add_argument("--cikti", type=Path, default=Path("outputs"))

    video = commands.add_parser("video", help="Bir MP4 dosyasında seçilen bölgeyi sınıflandır.")
    video.add_argument("--girdi", type=Path, required=True)
    video.add_argument("--cikti", type=Path, required=True)
    video.add_argument("--model", type=Path, default=Path("models/video-posture.json"))
    regions = video.add_mutually_exclusive_group()
    regions.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "GENİŞLİK", "YÜKSEKLİK"))
    regions.add_argument("--bolge-sec", action="store_true", help="İlk karede fare ile bölge seç.")
    video.add_argument("--pencere", type=int, default=5, help="Çoğunluk filtresindeki kare sayısı, varsayılan 5.")

    args = parser.parse_args()
    try:
        if args.command == "egit":
            train(args.veri, args.cikti)
        else:
            if args.pencere < 1:
                parser.error("--pencere en az 1 olmalı.")
            counts = analyze_video(args.model, args.girdi, args.cikti, args.roi, args.bolge_sec, args.pencere)
            summary = ', '.join(f'{state}: {count}' for state, count in zip(DISPLAY_LABELS, counts))
            print(f"{sum(counts)} kare işlendi. {summary}. Çıktı: {args.cikti}")
    except (OSError, ValueError, KeyError, RuntimeError, BadZipFile, cv2.error) as error:
        parser.exit(1, f"Hata: {error}\n")


if __name__ == "__main__":
    main()
