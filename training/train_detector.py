"""3-Sınıflı (0: cow, 1: person, 2: other_animal) genel YOLO11s sığır dedektörü eğitir ve ONNX'e aktarır.

Önyargısız ve genel çalışması için:
- İnsan sınıfı (`1: person`) kesinlikle diğer hayvanlardan ayrı tutulur (1.100+ COCO insan sahnesi + insan+sığır ortak sahneleri).
- Koyun, at, köpek, kedi, kuş, fil vb. hayvanlar (`2: other_animal`) açıkça ayrı eğitilir.
- Gürültülü tam-kare fallback kutuları kaldırılarak tek ineğin 2 kutuya bölünmesi önlenir.
- Üretimde YoloOnnxDetector yalnızca sınıf 0 (`cow`) tespitlerini marj ve IoS kontrolüyle yayınlar.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

COCO_PERSON_ID = 0
COCO_COW_ID = 19
COCO_OTHER_ANIMAL_IDS = [14, 15, 16, 17, 18, 20, 21, 22, 23]


def _box_iou_xyxy(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def _to_yolo_line(cls_id: int, box: list[float]) -> str:
    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in box]
    bw = max(0.005, x2 - x1)
    bh = max(0.005, y2 - y1)
    cx = min(1.0, max(0.0, x1 + bw * 0.5))
    cy = min(1.0, max(0.0, y1 + bh * 0.5))
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _write_yolo_sample(
    src_img: Path,
    labeled_boxes: list[tuple[int, list[float]]],
    img_dir: Path,
    lbl_dir: Path,
    stem: str,
) -> None:
    dst_img = img_dir / f"{stem}.jpg"
    dst_lbl = lbl_dir / f"{stem}.txt"
    if not dst_img.exists():
        shutil.copyfile(src_img, dst_img)
    lines = [_to_yolo_line(cid, box) for cid, box in labeled_boxes]
    dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _generate_synthetic_negatives(img_dir: Path, lbl_dir: Path, count: int = 50) -> None:
    rng = np.random.default_rng(42)
    for i in range(count):
        stem = f"synth_neg_{i:03d}"
        dst_img = img_dir / f"{stem}.jpg"
        dst_lbl = lbl_dir / f"{stem}.txt"
        if not dst_img.exists():
            h, w = int(rng.integers(240, 640)), int(rng.integers(240, 640))
            kind = i % 5
            if kind == 0:
                val = rng.integers(0, 256, size=(1, 1, 3), dtype=np.uint8)
                img = np.broadcast_to(val, (h, w, 3)).copy()
            elif kind == 1:
                img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            elif kind == 2:
                base = int(rng.integers(60, 180))
                img = np.clip(rng.normal(base, 18, size=(h, w, 3)), 0, 255).astype(np.uint8)
                for _ in range(int(rng.integers(4, 14))):
                    p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                    p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                    color = tuple(int(c) for c in rng.integers(30, 220, size=3))
                    cv2.line(img, p1, p2, color, int(rng.integers(2, 8)))
            elif kind == 3:
                y_grad = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
                top_c = rng.integers(80, 220, size=(1, 1, 3)).astype(np.float32)
                bot_c = np.array([[[35, 115, 55]]], dtype=np.float32) + rng.integers(-20, 30, size=(1, 1, 3))
                img = np.clip(top_c * (1 - y_grad) + bot_c * y_grad + rng.normal(0, 10, (h, w, 3)), 0, 255).astype(np.uint8)
            else:
                small = rng.integers(0, 256, size=(max(8, h // 16), max(8, w // 16), 3), dtype=np.uint8)
                img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
            cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(dst_img)
        dst_lbl.write_text("", encoding="utf-8")


def _extract_coco_boxes(
    coco_model: YOLO,
    img: np.ndarray,
    device: int | str,
    *,
    allow_cow: bool,
    allow_person: bool,
    allow_other: bool,
    conf_cow: float = 0.35,
    conf_non_cow: float = 0.30,
) -> list[tuple[int, list[float]]]:
    h, w = img.shape[:2]
    query_ids: list[int] = []
    if allow_cow:
        query_ids.append(COCO_COW_ID)
    if allow_person:
        query_ids.append(COCO_PERSON_ID)
    if allow_other:
        query_ids.extend(COCO_OTHER_ANIMAL_IDS)
    if not query_ids:
        return []

    res = coco_model.predict(img, classes=query_ids, conf=min(conf_cow, conf_non_cow), device=device, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []
    out: list[tuple[int, list[float]]] = []
    xyxys = res.boxes.xyxy.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy().astype(int)
    confs = res.boxes.conf.cpu().numpy()
    for xyxy, cid, cf in zip(xyxys, clss, confs):
        cand = [float(xyxy[0] / w), float(xyxy[1] / h), float(xyxy[2] / w), float(xyxy[3] / h)]
        if (cand[2] - cand[0]) < 0.03 or (cand[3] - cand[1]) < 0.03:
            continue
        if cid == COCO_COW_ID and allow_cow and cf >= conf_cow:
            out.append((0, cand))
        elif cid == COCO_PERSON_ID and allow_person and cf >= conf_non_cow:
            out.append((1, cand))
        elif cid in COCO_OTHER_ANIMAL_IDS and allow_other and cf >= conf_non_cow:
            out.append((2, cand))
    return out


def build_yolo_dataset(root: Path, prepared_manifest: Path, yolo_root: Path, base_weights: str) -> Path:
    if yolo_root.exists():
        shutil.rmtree(yolo_root)
    for split in ("train", "val"):
        (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest = json.loads(prepared_manifest.read_text(encoding="utf-8"))
    print(f"COCO önden eğitimli model ({base_weights}) ile 3-sınıflı (cow/person/other_animal) veri seti hazırlanıyor...", flush=True)
    coco_model = YOLO(base_weights)
    device = 0 if torch.cuda.is_available() else "cpu"

    stats: dict[str, int] = {}

    # 1. HAMK ahır kareleri (class 0 = cow — 2x ağırlıkla ahır recall'ı güçlü koru)
    for idx, rec in enumerate(manifest["hamk_frames"]):
        split = rec["split"]
        if split not in ("train", "val"):
            continue
        boxes = [(0, b) for b in rec["boxes_norm"]]
        repeats = 2 if split == "train" else 1
        for rep in range(repeats):
            _write_yolo_sample(
                Path(rec["image_path"]),
                boxes,
                yolo_root / "images" / split,
                yolo_root / "labels" / split,
                f"hamk_{idx:04d}_r{rep}",
            )
            stats[f"hamk_{split}"] = stats.get(f"hamk_{split}", 0) + 1

    # 2. UniqueData çoklu-inek mera görüntüleri (50 görüntü, 1031 gerçek kutu)
    for rec in manifest.get("uniquedata_frames", []):
        split = rec["split"]
        boxes = [(0, b) for b in rec["boxes_norm"]]
        repeats = 3 if split == "train" else 1
        for rep in range(repeats):
            _write_yolo_sample(Path(rec["image_path"]), boxes, yolo_root / "images" / split, yolo_root / "labels" / split, f"{rec['id']}_r{rep}")
            stats[f"ud_{split}"] = stats.get(f"ud_{split}", 0) + 1

    # 3. Wikimedia Commons (GT sığır + aynı karedeki insan/hayvan destek kutuları!)
    for rec in manifest["commons_frames"]:
        split = rec["split"]
        img_path = Path(rec["image_path"])
        labeled: list[tuple[int, list[float]]] = [(0, rec["gt_roi"])]
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            extras = _extract_coco_boxes(
                coco_model, img, device, allow_cow=True, allow_person=True, allow_other=True, conf_cow=0.35, conf_non_cow=0.35
            )
            for cid, cand in extras:
                if all(_box_iou_xyxy(cand, ex[1]) < 0.45 for ex in labeled):
                    labeled.append((cid, cand))
        repeats = 3 if split == "train" else 1
        for rep in range(repeats):
            _write_yolo_sample(
                img_path,
                labeled,
                yolo_root / "images" / split,
                yolo_root / "labels" / split,
                f"commons_{rec['id']}_r{rep}",
            )
            stats[f"commons_{split}"] = stats.get(f"commons_{split}", 0) + 1

    # 4. Animals-10 ek açık alan sığırları (hem sığır hem yanında varsa insan!)
    for rec in manifest.get("animals10_cows", []):
        split = rec["split"]
        img_path = Path(rec["image_path"])
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        boxes = _extract_coco_boxes(
            coco_model, img, device, allow_cow=True, allow_person=True, allow_other=False, conf_cow=0.38, conf_non_cow=0.35
        )
        if any(cid == 0 for cid, _ in boxes):
            _write_yolo_sample(img_path, boxes, yolo_root / "images" / split, yolo_root / "labels" / split, rec["id"])
            stats[f"a10_cow_{split}"] = stats.get(f"a10_cow_{split}", 0) + 1

    # 5. CattleBehaviours6 üst açı video kareleri — YALNIZCA temiz tespitli kutular (gürültülü tam-kare fallback yok!)
    for rec in manifest["video_frames"]:
        split = rec["split"]
        img_path = Path(rec["image_path"])
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        boxes = _extract_coco_boxes(
            coco_model, img, device, allow_cow=True, allow_person=False, allow_other=False, conf_cow=0.32
        )
        # Yalnızca tek bütün sığırı kapsayan temiz kutuları al (kısmi kafa/sırt kutularını ekleme!)
        clean_boxes = [
            (cid, b) for cid, b in boxes
            if (b[2] - b[0]) * (b[3] - b[1]) >= 0.22
        ]
        if not clean_boxes:
            continue
        _write_yolo_sample(img_path, clean_boxes, yolo_root / "images" / split, yolo_root / "labels" / split, f"clip_{rec['id']}")
        stats[f"video_{split}"] = stats.get(f"video_{split}", 0) + 1

    # 6. COCO GENEL (1.100+ İNSAN SAHNESİ + SIĞIR+İNSAN ORTAK SAHNELERİ + DİĞER HAYVANLAR + SAF ARKA PLAN!)
    for rec in manifest.get("coco_general_frames", []):
        img_path = Path(rec["image_path"])
        if not img_path.is_file():
            continue
        split = rec["split"]
        labeled = [(int(b["cls"]), b["box_norm"]) for b in rec.get("boxes", [])]
        # Sığır içeren COCO sahnelerini (özellikle sığır+insan birlikte olanları) 3x vurgula!
        repeats = 3 if (rec.get("bucket") == "cow" and split == "train") else 1
        for rep in range(repeats):
            _write_yolo_sample(
                img_path,
                labeled,
                yolo_root / "images" / split,
                yolo_root / "labels" / split,
                f"{rec['id']}_r{rep}",
            )
            stats[f"coco_{rec.get('bucket', 'gen')}_{split}"] = stats.get(f"coco_{rec.get('bucket', 'gen')}_{split}", 0) + 1

    # 7. Animals-10 KARIŞTIRICI HAYVANLAR (koyun/at/köpek/kedi/tavuk/fil -> 2: other_animal; karede insan varsa 1: person!)
    for rec in manifest.get("animals10_confusers", []):
        split = rec["split"]
        img_path = Path(rec["image_path"])
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        boxes = _extract_coco_boxes(
            coco_model, img, device, allow_cow=False, allow_person=True, allow_other=True, conf_non_cow=0.28
        )
        _write_yolo_sample(img_path, boxes, yolo_root / "images" / split, yolo_root / "labels" / split, rec["id"])
        stats[f"confuser_{split}"] = stats.get(f"confuser_{split}", 0) + 1

    # 8. COCO128 (ek insan=1, hayvan=2 ve boş arka plan sahneleri)
    coco128_img = root / "data" / "external" / "coco128" / "images" / "train2017"
    coco128_lbl = root / "data" / "external" / "coco128" / "labels" / "train2017"
    if coco128_img.is_dir():
        for idx, img_p in enumerate(sorted(coco128_img.glob("*.jpg"))):
            lbl_p = coco128_lbl / f"{img_p.stem}.txt"
            boxes_c: list[tuple[int, list[float]]] = []
            if lbl_p.is_file():
                for line in lbl_p.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    cid = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:])
                    box = [cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5]
                    if cid == COCO_COW_ID:
                        boxes_c.append((0, box))
                    elif cid == COCO_PERSON_ID:
                        boxes_c.append((1, box))
                    elif cid in COCO_OTHER_ANIMAL_IDS:
                        boxes_c.append((2, box))
            split = "val" if idx % 8 == 0 else "train"
            _write_yolo_sample(img_p, boxes_c, yolo_root / "images" / split, yolo_root / "labels" / split, f"coco128_{img_p.stem}")
            stats[f"coco128_{split}"] = stats.get(f"coco128_{split}", 0) + 1

    # 9. Sentetik boş ahır / mera / gürültü negatifleri
    _generate_synthetic_negatives(yolo_root / "images" / "train", yolo_root / "labels" / "train", count=50)
    _generate_synthetic_negatives(yolo_root / "images" / "val", yolo_root / "labels" / "val", count=15)

    yaml_path = yolo_root / "dataset.yaml"
    yaml_path.write_text(
        f"path: {yolo_root.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: cow\n"
        f"  1: person\n"
        f"  2: other_animal\n",
        encoding="utf-8",
    )
    print("YOLO v2.3 (3-sınıf: cow / person / other_animal) veri seti hazır:", dict(sorted(stats.items())), flush=True)
    return yaml_path


def train_and_export(root: Path, *, rebuild_dataset: bool = False) -> dict:
    prepared = root / "data" / "prepared_v2" / "prepared_manifest.json"
    yolo_root = root / "data" / "prepared_v2" / "yolo_cow_dataset_v23"
    local_weights = root / "data" / "prepared_v2" / "pretrained" / "yolo11s.pt"
    base_weights = str(local_weights) if local_weights.is_file() else "yolo11s.pt"

    yaml_path = yolo_root / "dataset.yaml"
    if rebuild_dataset or not yaml_path.is_file():
        yaml_path = build_yolo_dataset(root, prepared, yolo_root, base_weights)
    else:
        print(f"Hazır 3-sınıflı YOLO veri seti kullanılıyor: {yaml_path}", flush=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"YOLO11s v2.3 (3 sınıf: cow / person / other_animal) eğitimi başlıyor (device={device})...", flush=True)

    model = YOLO(base_weights)
    results = model.train(
        data=str(yaml_path),
        epochs=12,
        imgsz=640,
        batch=12,
        device=device,
        workers=0,
        amp=False,
        freeze=4,
        lr0=0.002,
        lrf=0.05,
        mosaic=0.75,
        close_mosaic=3,
        mixup=0.08,
        degrees=8.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.35,
        patience=5,
        project=str(root / "data" / "prepared_v2" / "runs"),
        name="cow_detector_yolo11s_v23",
        exist_ok=True,
        verbose=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))

    val_metrics = best_model.val(
        data=str(yaml_path),
        imgsz=640,
        device=device,
        project=str(root / "data" / "prepared_v2" / "runs"),
        name="val_yolo11s_v23",
        exist_ok=True,
        verbose=False,
    )
    ap50s = [float(v) for v in val_metrics.box.ap50] if len(val_metrics.box.ap50) > 0 else [float(val_metrics.box.map50)]
    cow_map50 = ap50s[0] if len(ap50s) > 0 else float(val_metrics.box.map50)
    person_map50 = ap50s[1] if len(ap50s) > 1 else 0.0
    other_map50 = ap50s[2] if len(ap50s) > 2 else 0.0
    print(
        f"Doğrulama mAP50 -> Tümü={val_metrics.box.map50:.4f} | "
        f"Sığır(0)={cow_map50:.4f} | İnsan(1)={person_map50:.4f} | Diğer(2)={other_map50:.4f}",
        flush=True,
    )

    exported = Path(
        best_model.export(
            format="onnx",
            imgsz=640,
            opset=17,
            simplify=False,
            dynamic=False,
        )
    )
    target_onnx = root / "models" / "cow_detector.onnx"
    target_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(exported, target_onnx)

    import onnxruntime as ort

    sess = ort.InferenceSession(target_onnx.read_bytes(), providers=["CPUExecutionProvider"])
    out_shape = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, 640, 640), dtype=np.float32)})[0].shape
    print(f"ONNX dedektör (v2.3) doğrulandı: {target_onnx} ({target_onnx.stat().st_size / 1e6:.1f} MB, shape={out_shape})", flush=True)

    summary = {
        "architecture": "yolo11",
        "backbone": "yolo11s",
        "classes": ["cow", "person", "other_animal"],
        "cow_class_ids": [0],
        "onnx_path": target_onnx.name,
        "input_size": 640,
        "val_map50_all": round(float(val_metrics.box.map50), 4),
        "val_map50_cow": round(cow_map50, 4),
        "val_map50_person": round(person_map50, 4),
        "val_map50_other_animal": round(other_map50, 4),
        "val_precision": round(float(val_metrics.box.mp), 4),
        "val_recall": round(float(val_metrics.box.mr), 4),
    }
    (root / "data" / "prepared_v2" / "detector_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    train_and_export(Path(__file__).resolve().parents[1])
