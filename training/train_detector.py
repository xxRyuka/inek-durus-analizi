"""v2.4 — Kalabalık Çoklu-İnek Ayrımı Odaklı 3-Sınıflı (0: cow, 1: person, 2: other_animal) YOLO11m @ 800px Dedektör Eğitimi.

v2.3 -> v2.4 temel iyileştirmeler:
- COCO 2017 `train2017` temiz sığır sahneleri (~1.900+ görüntü, ~8.000+ sıkı bireysel kutu, iscrowd=0) entegre edilir.
- Çoklu-inek (>=3 sığır) sahneleri ve UniqueData/HAMK kalabalık sürüleri yüksek ağırlıkla eğitilir.
- 2+ bireysel ineği tek dev kutuda birleştiren kaba/bileşik etiketler eğitim setinden otomatik ayıklanır.
- Daha güçlü omurga (`YOLO11m`), yüksek çözünürlük (`800×800`), tam ağ ince ayarı (`freeze=0`),
  `mosaic=1.0` + `copy_paste=0.20`, sıkı kutu cezası (`box=8.5`) ve `36 epoch` kosinüs LR ile RTX 5070'te eğitilir.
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

INPUT_SIZE = 800
BACKBONE_NAME = "yolo11m"


def _box_iou_xyxy(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def _box_ios_xyxy(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    smaller = min(area_a, area_b)
    return inter / max(1e-9, smaller)


def _box_area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _remove_composite_cow_boxes(labeled: list[tuple[int, list[float]]]) -> list[tuple[int, list[float]]]:
    """Eğitim etiketlerinde 2+ ayrı bireysel ineği içine alan birleşik grup kutularını temizler."""
    cow_indices = [i for i, (cid, _) in enumerate(labeled) if cid == 0]
    if len(cow_indices) < 3:
        return labeled

    drop: set[int] = set()
    for i in cow_indices:
        outer = labeled[i][1]
        o_area = _box_area(outer)
        if o_area <= 0:
            continue
        inners = [
            labeled[j][1]
            for j in cow_indices
            if j != i and _box_area(labeled[j][1]) <= o_area * 0.78 and _box_ios_xyxy(labeled[j][1], outer) >= 0.75
        ]
        if len(inners) < 2:
            continue
        distinct: list[list[float]] = []
        for cand in sorted(inners, key=_box_area, reverse=True):
            if all(_box_iou_xyxy(cand, sel) < 0.45 for sel in distinct):
                distinct.append(cand)
        if len(distinct) >= 2 and sum(_box_area(d) for d in distinct) >= o_area * 0.35:
            drop.add(i)

    if not drop:
        return labeled
    return [item for i, item in enumerate(labeled) if i not in drop]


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
    cleaned = _remove_composite_cow_boxes(labeled_boxes)
    dst_img = img_dir / f"{stem}.jpg"
    dst_lbl = lbl_dir / f"{stem}.txt"
    if not dst_img.exists():
        shutil.copyfile(src_img, dst_img)
    lines = [_to_yolo_line(cid, box) for cid, box in cleaned]
    dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _generate_synthetic_negatives(img_dir: Path, lbl_dir: Path, count: int = 40) -> None:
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
    conf_cow: float = 0.32,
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

    res = coco_model.predict(
        img,
        classes=query_ids,
        conf=min(conf_cow, conf_non_cow),
        iou=0.60,
        imgsz=INPUT_SIZE,
        device=device,
        verbose=False,
    )[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []
    out: list[tuple[int, list[float]]] = []
    xyxys = res.boxes.xyxy.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy().astype(int)
    confs = res.boxes.conf.cpu().numpy()
    for xyxy, cid, cf in zip(xyxys, clss, confs):
        cand = [float(xyxy[0] / w), float(xyxy[1] / h), float(xyxy[2] / w), float(xyxy[3] / h)]
        if (cand[2] - cand[0]) < 0.02 or (cand[3] - cand[1]) < 0.02:
            continue
        if cid == COCO_COW_ID and allow_cow and cf >= conf_cow:
            out.append((0, cand))
        elif cid == COCO_PERSON_ID and allow_person and cf >= conf_non_cow:
            out.append((1, cand))
        elif cid in COCO_OTHER_ANIMAL_IDS and allow_other and cf >= conf_non_cow:
            out.append((2, cand))
    return out


def _resolve_base_weights(root: Path) -> str:
    pretrained_dir = root / "data" / "prepared_v2" / "pretrained"
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    target = pretrained_dir / f"{BACKBONE_NAME}.pt"
    if target.is_file():
        return str(target)
    # Ultralytics ilk kullanımda ağırlığı indirir; önbellek için pretrained/ içine kopyala
    print(f"Ön-eğitimli {BACKBONE_NAME}.pt hazırlanıyor (~40 MB)...", flush=True)
    _ = YOLO(f"{BACKBONE_NAME}.pt")
    downloaded = Path(f"{BACKBONE_NAME}.pt")
    if downloaded.is_file():
        shutil.move(str(downloaded), str(target))
        return str(target)
    return f"{BACKBONE_NAME}.pt"


def build_yolo_dataset(root: Path, prepared_manifest: Path, yolo_root: Path, base_weights: str) -> Path:
    if yolo_root.exists():
        shutil.rmtree(yolo_root)
    for split in ("train", "val"):
        (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest = json.loads(prepared_manifest.read_text(encoding="utf-8"))
    print(f"COCO önden eğitimli model ({base_weights}) ile v2.4 kalabalık çoklu-inek veri seti hazırlanıyor...", flush=True)
    coco_model = YOLO(base_weights)
    device = 0 if torch.cuda.is_available() else "cpu"

    stats: dict[str, int] = {}

    # 1. COCO 2017 TRAIN temiz sığır sahneleri (~1.900+ görüntü, iscrowd=0 sıkı bireysel kutular!)
    coco_tr_path = root / "data" / "external" / "coco_train_cows" / "coco_train_cows_manifest.json"
    if coco_tr_path.is_file():
        coco_tr = json.loads(coco_tr_path.read_text(encoding="utf-8"))
        for rec in coco_tr.get("records", []):
            img_path = Path(rec["image_path"])
            if not img_path.is_file():
                continue
            split = rec["split"]
            labeled = [(int(b["cls"]), b["box_norm"]) for b in rec.get("boxes", [])]
            if not any(cid == 0 for cid, _ in labeled):
                continue
            cow_n = int(rec.get("cow_count", sum(1 for cid, _ in labeled if cid == 0)))
            # Kalabalık çoklu-inek (3+ sığır) sahnelerini 2x vurgula!
            repeats = 2 if (split == "train" and cow_n >= 3) else 1
            for rep in range(repeats):
                _write_yolo_sample(
                    img_path,
                    labeled,
                    yolo_root / "images" / split,
                    yolo_root / "labels" / split,
                    f"{rec['id']}_r{rep}",
                )
                key = f"cocotr_{'crowd' if cow_n >= 3 else 'std'}_{split}"
                stats[key] = stats.get(key, 0) + 1
    else:
        print("UYARI: coco_train_cows_manifest.json bulunamadı; mevcut verilerle devam ediliyor.", flush=True)

    # 2. HAMK kalabalık ahır kareleri (ortalama 12.3 sığır/kare — 2x ağırlık)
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

    # 3. UniqueData çoklu-inek sürü görüntüleri (ortalama 20 sığır/kare — 4x ağırlık)
    for rec in manifest.get("uniquedata_frames", []):
        split = rec["split"]
        boxes = [(0, b) for b in rec["boxes_norm"]]
        repeats = 4 if split == "train" else 1
        for rep in range(repeats):
            _write_yolo_sample(
                Path(rec["image_path"]),
                boxes,
                yolo_root / "images" / split,
                yolo_root / "labels" / split,
                f"{rec['id']}_r{rep}",
            )
            stats[f"ud_{split}"] = stats.get(f"ud_{split}", 0) + 1

    # 4. Wikimedia Commons — Kaba gt_roi birden fazla ineği kapsıyorsa sıkı bireysel kutularla değiştir!
    for rec in manifest["commons_frames"]:
        split = rec["split"]
        img_path = Path(rec["image_path"])
        gt_roi = rec["gt_roi"]
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        labeled: list[tuple[int, list[float]]] = []
        if img is not None:
            extras = _extract_coco_boxes(
                coco_model, img, device, allow_cow=True, allow_person=True, allow_other=True, conf_cow=0.30, conf_non_cow=0.35
            )
            cow_extras = [b for cid, b in extras if cid == 0]
            inners_in_gt = [
                b for b in cow_extras
                if _box_area(b) <= _box_area(gt_roi) * 0.78 and _box_ios_xyxy(b, gt_roi) >= 0.70
            ]
            if len(inners_in_gt) >= 2:
                # Kaba ROI birden fazla ineği birleştiriyormuş -> bireysel COCO kutularını kullan!
                labeled = list(extras)
            else:
                labeled = [(0, gt_roi)]
                for cid, cand in extras:
                    if all(_box_iou_xyxy(cand, ex[1]) < 0.45 for ex in labeled):
                        labeled.append((cid, cand))
        else:
            labeled = [(0, gt_roi)]

        repeats = 2 if split == "train" else 1
        for rep in range(repeats):
            _write_yolo_sample(
                img_path,
                labeled,
                yolo_root / "images" / split,
                yolo_root / "labels" / split,
                f"commons_{rec['id']}_r{rep}",
            )
            stats[f"commons_{split}"] = stats.get(f"commons_{split}", 0) + 1

    # 5. Animals-10 açık alan sığırları
    for rec in manifest.get("animals10_cows", []):
        split = rec["split"]
        img_path = Path(rec["image_path"])
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        boxes = _extract_coco_boxes(
            coco_model, img, device, allow_cow=True, allow_person=True, allow_other=False, conf_cow=0.36, conf_non_cow=0.35
        )
        if any(cid == 0 for cid, _ in boxes):
            _write_yolo_sample(img_path, boxes, yolo_root / "images" / split, yolo_root / "labels" / split, rec["id"])
            stats[f"a10_cow_{split}"] = stats.get(f"a10_cow_{split}", 0) + 1

    # 6. CattleBehaviours6 üst açı video kareleri (temiz kutular)
    for rec in manifest["video_frames"]:
        split = rec["split"]
        img_path = Path(rec["image_path"])
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        boxes = _extract_coco_boxes(
            coco_model, img, device, allow_cow=True, allow_person=False, allow_other=False, conf_cow=0.32
        )
        clean_boxes = [(cid, b) for cid, b in boxes if _box_area(b) >= 0.14]
        if not clean_boxes:
            continue
        _write_yolo_sample(img_path, clean_boxes, yolo_root / "images" / split, yolo_root / "labels" / split, f"clip_{rec['id']}")
        stats[f"video_{split}"] = stats.get(f"video_{split}", 0) + 1

    # 7. COCO val genel (insan + diğer hayvan + arka plan + sığır — negatif oranı dengeli!)
    person_train_kept = 0
    bg_train_kept = 0
    for rec in manifest.get("coco_general_frames", []):
        img_path = Path(rec["image_path"])
        if not img_path.is_file():
            continue
        split = rec["split"]
        bucket = rec.get("bucket", "gen")
        if split == "train" and bucket == "person":
            if person_train_kept >= 750:
                continue
            person_train_kept += 1
        elif split == "train" and bucket == "bg":
            if bg_train_kept >= 200:
                continue
            bg_train_kept += 1

        labeled = [(int(b["cls"]), b["box_norm"]) for b in rec.get("boxes", [])]
        repeats = 2 if (bucket == "cow" and split == "train") else 1
        for rep in range(repeats):
            _write_yolo_sample(
                img_path,
                labeled,
                yolo_root / "images" / split,
                yolo_root / "labels" / split,
                f"{rec['id']}_r{rep}",
            )
            stats[f"coco_{bucket}_{split}"] = stats.get(f"coco_{bucket}_{split}", 0) + 1

    # 8. Animals-10 KARIŞTIRICI HAYVANLAR (koyun/at/köpek/kedi/tavuk/fil -> 2: other_animal)
    confuser_train_kept = 0
    for rec in manifest.get("animals10_confusers", []):
        split = rec["split"]
        if split == "train":
            if confuser_train_kept >= 450:
                continue
            confuser_train_kept += 1
        img_path = Path(rec["image_path"])
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        boxes = _extract_coco_boxes(
            coco_model, img, device, allow_cow=False, allow_person=True, allow_other=True, conf_non_cow=0.28
        )
        _write_yolo_sample(img_path, boxes, yolo_root / "images" / split, yolo_root / "labels" / split, rec["id"])
        stats[f"confuser_{split}"] = stats.get(f"confuser_{split}", 0) + 1

    # 9. COCO128 + sentetik negatifler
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

    _generate_synthetic_negatives(yolo_root / "images" / "train", yolo_root / "labels" / "train", count=40)
    _generate_synthetic_negatives(yolo_root / "images" / "val", yolo_root / "labels" / "val", count=12)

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
    print("YOLO v2.4 (kalabalık çoklu-inek + 3 sınıf) veri seti hazır:", dict(sorted(stats.items())), flush=True)
    return yaml_path


def train_and_export(root: Path, *, rebuild_dataset: bool = False) -> dict:
    prepared = root / "data" / "prepared_v2" / "prepared_manifest.json"
    yolo_root = root / "data" / "prepared_v2" / "yolo_cow_dataset_v24"
    base_weights = _resolve_base_weights(root)

    yaml_path = yolo_root / "dataset.yaml"
    if rebuild_dataset or not yaml_path.is_file():
        yaml_path = build_yolo_dataset(root, prepared, yolo_root, base_weights)
    else:
        print(f"Hazır v2.4 YOLO veri seti kullanılıyor: {yaml_path}", flush=True)

    device = 0 if torch.cuda.is_available() else "cpu"
    print(
        f"{BACKBONE_NAME.upper()} v2.4 @ {INPUT_SIZE}px (3 sınıf: cow / person / other_animal) "
        f"eğitimi başlıyor (device={device})...",
        flush=True,
    )

    model = YOLO(base_weights)
    results = model.train(
        data=str(yaml_path),
        epochs=25,
        imgsz=INPUT_SIZE,
        batch=8,
        device=device,
        workers=4,
        amp=True,
        freeze=0,
        optimizer="AdamW",
        lr0=0.0012,
        lrf=0.02,
        cos_lr=True,
        warmup_epochs=3.0,
        box=8.5,
        cls=0.6,
        mosaic=1.0,
        close_mosaic=5,
        erasing=0.20,
        mixup=0.05,
        scale=0.55,
        degrees=8.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.35,
        patience=7,
        project=str(root / "data" / "prepared_v2" / "runs"),
        name=f"cow_detector_{BACKBONE_NAME}_v24",
        exist_ok=True,
        verbose=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))

    val_metrics = best_model.val(
        data=str(yaml_path),
        imgsz=INPUT_SIZE,
        iou=0.60,
        device=device,
        project=str(root / "data" / "prepared_v2" / "runs"),
        name=f"val_{BACKBONE_NAME}_v24",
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
            imgsz=INPUT_SIZE,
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
    out_shape = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)})[0].shape
    print(
        f"ONNX dedektör (v2.4 {BACKBONE_NAME}@{INPUT_SIZE}) doğrulandı: "
        f"{target_onnx} ({target_onnx.stat().st_size / 1e6:.1f} MB, shape={out_shape})",
        flush=True,
    )

    summary = {
        "architecture": "yolo11",
        "backbone": BACKBONE_NAME,
        "classes": ["cow", "person", "other_animal"],
        "cow_class_ids": [0],
        "onnx_path": target_onnx.name,
        "input_size": INPUT_SIZE,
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
