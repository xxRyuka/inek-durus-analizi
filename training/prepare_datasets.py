"""HAMK, Tam CattleBehaviours6 (1762 klip), Wikimedia Commons, UniqueData, Animals-10, COCO Genel (İnsan/Hayvan/Arka Plan) ve Kullanıcı Geri Bildirimlerini sızıntısız hazırlar."""

from __future__ import annotations

import ast
import csv
import json
import random
import re
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import polars as pl

from cattle_vision.infrastructure.persistence.feedback_store import FeedbackStore

HAMK_GROUPS = {
    "train": (1, 3, 4, 6, 7, 8, 9),
    "val": (5, 10),
    "test": (2, 11),
}
HAMK_FRAME_RE = re.compile(r"BarnCam-01-(\d+)_frame_\d+_.*\.jpg")

CB6_CLASS_MAP = {
    "lying-ruminating": 0,
    "lying-self-grooming": 0,
    "standing-ruminating": 1,
    "standing-ruminating-part2": 1,
    "standing-self-grooming": 1,
    "drinking": 1,
    "feeding": 1,
}

ANIMALS10_COW = 3
ANIMALS10_CONFUSERS = {
    "sheep": (7, 260),
    "horse": (6, 260),
    "dog": (4, 120),
    "cat": (1, 60),
    "chicken": (2, 60),
    "elephant": (5, 60),
}


@dataclass
class CropSample:
    image_path: str
    class_id: int  # 0 = lying, 1 = standing, 2 = not_cow
    domain: str    # barn | photo | video | not_cow
    split: str     # train | val | test
    box_norm: list[float]  # [x1, y1, x2, y2] in [0, 1]
    source_id: str


def _box_iou_norm(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, aa + ab - inter)


def _split_commons_by_artist(samples: list[dict]) -> tuple[list[dict], list[dict]]:
    authors: dict[str, list[dict]] = defaultdict(list)
    for item in samples:
        authors[item.get("artist") or item["id"]].append(item)
    groups = sorted(authors)
    random.Random(163).shuffle(groups)
    val: list[dict] = []
    while len(val) < 20 or min(np.bincount([row["class_id"] for row in val], minlength=2)) < 7:
        val.extend(authors.pop(groups.pop()))
    train = [item for grp in authors.values() for item in grp]
    return train, val


def _extract_video_frames_from_bytes(mp4_bytes: bytes, count: int) -> list[np.ndarray]:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(mp4_bytes)
        tmp_path = Path(tmp.name)
    try:
        cap = cv2.VideoCapture(str(tmp_path))
        frames: list[np.ndarray] = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            cap.release()
    finally:
        tmp_path.unlink(missing_ok=True)
    if not frames:
        return []
    indices = np.linspace(0, len(frames) - 1, min(count, len(frames))).astype(int)
    return [frames[i] for i in indices]


def _extract_video_frames(video_path: Path, count: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        return []
    indices = np.linspace(0, len(frames) - 1, min(count, len(frames))).astype(int)
    return [frames[i] for i in indices]


def prepare_all(root: Path, work_dir: Path) -> Path:
    """Tüm veri kaynaklarını sızıntısız biçimde diskte düzenler (v2.3: 3 sınıflı + not_cow veto + geri bildirim)."""
    hamk_zip = root / "data" / "CowAnalysis_Dataset.zip"
    cb6_zip = root / "data" / "CattleBehaviours6.zip"
    commons_json = root / "evaluation" / "commons.json"
    commons_dir = root / "data" / "commons"
    video_train_json = root / "evaluation" / "video_training.json"
    video_cache_dir = root / "data" / "video-development"

    fresh_titles = {
        row["title"]
        for row in json.loads((root / "evaluation" / "fresh.json").read_text(encoding="utf-8"))["samples"]
    }
    test_clip_sources = {
        row["source"]
        for row in json.loads((root / "evaluation" / "clips.json").read_text(encoding="utf-8"))["samples"]
    }
    val_clip_sources = {
        row["source"]
        for row in json.loads(video_train_json.read_text(encoding="utf-8"))["samples"]
        if row["split"] == "validation"
    }

    hamk_dir = work_dir / "hamk_frames"
    video_frames_dir = work_dir / "video_frames_full"
    animals_dir = work_dir / "animals10_subset"
    for d in (hamk_dir, video_frames_dir, animals_dir):
        d.mkdir(parents=True, exist_ok=True)

    split_for_group = {grp: sp for sp, groups in HAMK_GROUPS.items() for grp in groups}
    samples: list[CropSample] = []
    hamk_frame_records: list[dict] = []

    # 1. HAMK ahır veri seti (+ inek olmayan ahır arka plan kırpımları)
    print("[1/7] HAMK ahır veri seti işleniyor...", flush=True)
    rng_bg = random.Random(202602)
    with ZipFile(hamk_zip) as zf:
        img_names = sorted(n for n in zf.namelist() if "/images/" in n and n.endswith(".jpg"))
        for idx, name in enumerate(img_names):
            fname = Path(name).name
            m = HAMK_FRAME_RE.fullmatch(fname)
            if not m:
                continue
            split = split_for_group[int(m[1])]
            out_img = hamk_dir / split / f"{idx:04d}_{fname}"
            out_img.parent.mkdir(parents=True, exist_ok=True)
            if not out_img.exists():
                out_img.write_bytes(zf.read(name))

            lbl_name = name.replace("/images/", "/labels/").removesuffix(".jpg") + ".txt"
            boxes_norm: list[list[float]] = []
            classes: list[int] = []
            for box_idx, line in enumerate(zf.read(lbl_name).decode("utf-8").splitlines()):
                if not line.strip():
                    continue
                cls_str, cx, cy, bw, bh = line.split()
                cid = int(cls_str)
                cx_f, cy_f, bw_f, bh_f = float(cx), float(cy), float(bw), float(bh)
                x1 = max(0.0, min(1.0, cx_f - bw_f * 0.5))
                y1 = max(0.0, min(1.0, cy_f - bh_f * 0.5))
                x2 = max(0.0, min(1.0, cx_f + bw_f * 0.5))
                y2 = max(0.0, min(1.0, cy_f + bh_f * 0.5))
                if x2 - x1 < 0.01 or y2 - y1 < 0.01:
                    continue
                boxes_norm.append([x1, y1, x2, y2])
                classes.append(cid)
                samples.append(
                    CropSample(
                        image_path=str(out_img),
                        class_id=cid,
                        domain="barn",
                        split=split,
                        box_norm=[x1, y1, x2, y2],
                        source_id=f"hamk_{idx:04d}_{box_idx}",
                    )
                )
            hamk_frame_records.append(
                {"image_path": str(out_img), "split": split, "boxes_norm": boxes_norm, "classes": classes}
            )

            # Sadece train/val ahır karelerinden inekle örtüşmeyen zor ahır arka planı (boş yataklık, korkuluk, zemin) kırpımları ekle
            if split in ("train", "val") and boxes_norm:
                target_bg = 2 if split == "train" else 1
                added_bg = 0
                for _attempt in range(18):
                    if added_bg >= target_bg:
                        break
                    bw_r = rng_bg.uniform(0.08, 0.22)
                    bh_r = rng_bg.uniform(0.14, 0.38)
                    rx1 = rng_bg.uniform(0.0, 1.0 - bw_r)
                    ry1 = rng_bg.uniform(0.0, 1.0 - bh_r)
                    cand = [rx1, ry1, rx1 + bw_r, ry1 + bh_r]
                    if all(_box_iou_norm(cand, b) < 0.05 for b in boxes_norm):
                        samples.append(
                            CropSample(
                                image_path=str(out_img),
                                class_id=2,
                                domain="not_cow",
                                split=split,
                                box_norm=cand,
                                source_id=f"hamk_bg_{idx:04d}_{added_bg}",
                            )
                        )
                        added_bg += 1

    # 2. Wikimedia Commons (geliştirme kümesi)
    print("[2/7] Wikimedia Commons (geliştirme kümesi) işleniyor...", flush=True)
    commons_items = json.loads(commons_json.read_text(encoding="utf-8"))["samples"]
    for item in commons_items:
        if item["title"] in fresh_titles:
            raise ValueError(f"Veri sızıntısı tespit edildi: {item['title']}")
    c_train, c_val = _split_commons_by_artist(commons_items)
    commons_frame_records: list[dict] = []
    for split_name, subset in (("train", c_train), ("val", c_val)):
        for item in subset:
            img_path = commons_dir / f"{item['id']}.jpg"
            if not img_path.is_file():
                continue
            roi = [float(v) for v in item["roi"]]
            samples.append(
                CropSample(
                    image_path=str(img_path),
                    class_id=int(item["class_id"]),
                    domain="photo",
                    split=split_name,
                    box_norm=roi,
                    source_id=item["id"],
                )
            )
            commons_frame_records.append(
                {
                    "image_path": str(img_path),
                    "split": split_name,
                    "gt_roi": roi,
                    "class_id": int(item["class_id"]),
                    "id": item["id"],
                }
            )

    # 3. TAM CattleBehaviours6 arşivi (1762 klip — test klipleri kesinlikle hariç!)
    print("[3/7] Tam CattleBehaviours6 (1762 klip) çıkarılıyor...", flush=True)
    video_frame_records: list[dict] = []
    cb6_used_clips = {"train": 0, "val": 0}
    if cb6_zip.is_file():
        with ZipFile(cb6_zip) as zf:
            mp4s = sorted(n for n in zf.namelist() if n.endswith(".mp4"))
            for clip_idx, entry in enumerate(mp4s):
                parts = Path(entry).parts
                folder = parts[-2]
                fname = parts[-1]
                rel_source = f"{folder}/{fname}"
                if rel_source in test_clip_sources:
                    continue
                if folder not in CB6_CLASS_MAP:
                    continue
                cls_id = CB6_CLASS_MAP[folder]
                split_name = "val" if rel_source in val_clip_sources else "train"
                stem = f"{folder}__{Path(fname).stem}"
                n_frames = 5 if split_name == "val" else (4 if cls_id == 0 else 2)
                expected_paths = [
                    video_frames_dir / split_name / f"{stem}_f{fi:02d}.jpg" for fi in range(n_frames)
                ]
                if not all(p.exists() for p in expected_paths):
                    frames = _extract_video_frames_from_bytes(zf.read(entry), n_frames)
                    for fi, fr in enumerate(frames):
                        out_fr = video_frames_dir / split_name / f"{stem}_f{fi:02d}.jpg"
                        out_fr.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(out_fr)
                existing_frames = [p for p in expected_paths if p.exists()]
                if not existing_frames:
                    continue
                cb6_used_clips[split_name] += 1
                for fi, out_fr in enumerate(existing_frames):
                    samples.append(
                        CropSample(
                            image_path=str(out_fr),
                            class_id=cls_id,
                            domain="video",
                            split=split_name,
                            box_norm=[0.0, 0.0, 1.0, 1.0],
                            source_id=f"{stem}_f{fi:02d}",
                        )
                    )
                    if (split_name == "val" and fi in (0, 2, 4)) or (
                        split_name == "train" and fi == 0 and clip_idx % 4 == 0
                    ):
                        video_frame_records.append(
                            {
                                "image_path": str(out_fr),
                                "split": split_name,
                                "class_id": cls_id,
                                "id": f"{stem}_f{fi:02d}",
                            }
                        )
        print(f"  CattleBehaviours6 kullanılan klipler: {cb6_used_clips}", flush=True)
    else:
        for item in json.loads(video_train_json.read_text(encoding="utf-8"))["samples"]:
            if item["source"] in test_clip_sources:
                continue
            clip_path = video_cache_dir / item["cache"]
            if not clip_path.is_file():
                continue
            split_name = "train" if item["split"] == "train" else "val"
            frames = _extract_video_frames(clip_path, 5)
            stem = clip_path.stem
            for fi, fr in enumerate(frames):
                out_fr = video_frames_dir / split_name / f"{stem}_f{fi:02d}.jpg"
                out_fr.parent.mkdir(parents=True, exist_ok=True)
                if not out_fr.exists():
                    cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(out_fr)
                samples.append(
                    CropSample(str(out_fr), int(item["class_id"]), "video", split_name, [0.0, 0.0, 1.0, 1.0], f"{stem}_f{fi:02d}")
                )

    # 4. UniqueData çoklu-inek mera dedektör veri seti
    print("[4/7] UniqueData çoklu-inek mera kutuları hazırlanıyor...", flush=True)
    ud_root = root / "data" / "external" / "uniquedata_cows"
    ud_records: list[dict] = []
    if (ud_root / "cows-detection-dataset.csv").is_file():
        rows = list(csv.DictReader((ud_root / "cows-detection-dataset.csv").open(encoding="utf-8")))
        rng_ud = random.Random(77)
        rng_ud.shuffle(rows)
        for idx, row in enumerate(rows):
            img_path = ud_root / "extracted" / Path(row["image_name"]).name
            if not img_path.is_file():
                continue
            img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            annos = ast.literal_eval(row["annotations"])
            boxes_norm = []
            for a in annos:
                if a.get("label") != "cow" or len(a.get("points", [])) != 2:
                    continue
                (x1, y1), (x2, y2) = a["points"]
                bx1, bx2 = max(0.0, min(1.0, min(x1, x2) / w)), max(0.0, min(1.0, max(x1, x2) / w))
                by1, by2 = max(0.0, min(1.0, min(y1, y2) / h)), max(0.0, min(1.0, max(y1, y2) / h))
                if bx2 - bx1 >= 0.01 and by2 - by1 >= 0.01:
                    boxes_norm.append([bx1, by1, bx2, by2])
            if boxes_norm:
                split = "val" if idx < 8 else "train"
                ud_records.append(
                    {"image_path": str(img_path), "split": split, "boxes_norm": boxes_norm, "id": f"ud_{row['image_id']}"}
                )
    print(f"  UniqueData: {len(ud_records)} görüntü, {sum(len(r['boxes_norm']) for r in ud_records)} kutu", flush=True)

    # 5. Rapidata/Animals-10 (ek sığırlar + koyun/at/köpek/kedi/tavuk/fil zor negatifleri -> not_cow kırpımları dahil!)
    print("[5/7] Animals-10 (ek sığırlar + zor negatif hayvanlar) çıkarılıyor...", flush=True)
    animals_parquet = root / "data" / "external" / "animals10.parquet"
    animals_cows: list[dict] = []
    animals_confusers: list[dict] = []
    if animals_parquet.is_file():
        df = pl.read_parquet(animals_parquet)
        rng_a = random.Random(2026)

        cow_df = df.filter(pl.col("label") == ANIMALS10_COW)
        cow_indices = list(range(len(cow_df)))
        rng_a.shuffle(cow_indices)
        for n, ridx in enumerate(cow_indices[:360]):
            split = "val" if n < 45 else "train"
            out_p = animals_dir / "cows" / split / f"a10_cow_{n:04d}.jpg"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if not out_p.exists():
                raw = cow_df["image"][ridx]["bytes"]
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is None or min(img.shape[:2]) < 120:
                    continue
                cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(out_p)
            if out_p.exists():
                animals_cows.append({"image_path": str(out_p), "split": split, "id": f"a10_cow_{n:04d}"})

        for animal_name, (lbl_id, count) in ANIMALS10_CONFUSERS.items():
            sub_df = df.filter(pl.col("label") == lbl_id)
            idxs = list(range(len(sub_df)))
            rng_a.shuffle(idxs)
            val_cut = max(10, int(round(count * 0.14)))
            for n, ridx in enumerate(idxs[:count]):
                split = "val" if n < val_cut else "train"
                out_p = animals_dir / "confusers" / split / f"a10_{animal_name}_{n:04d}.jpg"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                if not out_p.exists():
                    raw = sub_df["image"][ridx]["bytes"]
                    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if img is None or min(img.shape[:2]) < 120:
                        continue
                    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(out_p)
                if out_p.exists():
                    animals_confusers.append(
                        {"image_path": str(out_p), "split": split, "animal": animal_name, "id": f"a10_{animal_name}_{n:04d}"}
                    )
                    # 2. Aşama Sınıflandırıcı için not_cow (class 2) kırpımı!
                    samples.append(
                        CropSample(
                            image_path=str(out_p),
                            class_id=2,
                            domain="not_cow",
                            split=split,
                            box_norm=[0.04, 0.04, 0.96, 0.96],
                            source_id=f"a10_nc_{animal_name}_{n:04d}",
                        )
                    )
        print(
            f"  Animals-10: {len(animals_cows)} ek sığır, {len(animals_confusers)} zor negatif hayvan.",
            flush=True,
        )

    # 6. COCO Genel (İnsan, Sığır+İnsan, Diğer Hayvanlar, Genel Arka Plan — önyargısız gerçek dünya çeşitliliği!)
    print("[6/7] COCO Genel (insan / diğer hayvan / arka plan) ekleniyor...", flush=True)
    coco_general_path = root / "data" / "external" / "coco_val_general" / "coco_general_manifest.json"
    coco_general_frames: list[dict] = []
    coco_nc_counts = {"person": 0, "animal": 0, "bg": 0}
    if coco_general_path.is_file():
        coco_data = json.loads(coco_general_path.read_text(encoding="utf-8"))
        coco_general_frames = coco_data.get("records", [])
        rng_c = random.Random(202603)
        for rec in coco_general_frames:
            img_p = rec["image_path"]
            if not Path(img_p).is_file():
                continue
            split = rec["split"]
            boxes = rec.get("boxes", [])
            person_boxes = [b["box_norm"] for b in boxes if b["cls"] == 1]
            animal_boxes = [b["box_norm"] for b in boxes if b["cls"] == 2]
            cow_boxes = [b["box_norm"] for b in boxes if b["cls"] == 0]

            # Her insan sahnesinden en fazla 2 büyük insan kutusunu not_cow (sınıf 2) kırpımı olarak ekle
            big_persons = [b for b in person_boxes if (b[2] - b[0]) * (b[3] - b[1]) >= 0.03]
            rng_c.shuffle(big_persons)
            for pi, pb in enumerate(big_persons[:2]):
                if any(_box_iou_norm(pb, cb) > 0.15 for cb in cow_boxes):
                    continue
                samples.append(
                    CropSample(
                        image_path=img_p,
                        class_id=2,
                        domain="not_cow",
                        split=split,
                        box_norm=pb,
                        source_id=f"{rec['id']}_person_{pi}",
                    )
                )
                coco_nc_counts["person"] += 1

            # Diğer hayvan kutuları (at, koyun, köpek, kedi vb.)
            big_animals = [b for b in animal_boxes if (b[2] - b[0]) * (b[3] - b[1]) >= 0.03]
            for ai, ab in enumerate(big_animals[:2]):
                if any(_box_iou_norm(ab, cb) > 0.15 for cb in cow_boxes):
                    continue
                samples.append(
                    CropSample(
                        image_path=img_p,
                        class_id=2,
                        domain="not_cow",
                        split=split,
                        box_norm=ab,
                        source_id=f"{rec['id']}_animal_{ai}",
                    )
                )
                coco_nc_counts["animal"] += 1

            # Saf arka plan sahnelerinden rastgele nesne/sahne kırpımı (kovalar, direkler, sandalyeler, araçlar vb.)
            if rec.get("bucket") == "bg" and not cow_boxes:
                bw_r = rng_c.uniform(0.25, 0.60)
                bh_r = rng_c.uniform(0.25, 0.60)
                rx1 = rng_c.uniform(0.0, 1.0 - bw_r)
                ry1 = rng_c.uniform(0.0, 1.0 - bh_r)
                samples.append(
                    CropSample(
                        image_path=img_p,
                        class_id=2,
                        domain="not_cow",
                        split=split,
                        box_norm=[rx1, ry1, rx1 + bw_r, ry1 + bh_r],
                        source_id=f"{rec['id']}_bg",
                    )
                )
                coco_nc_counts["bg"] += 1
        print(f"  COCO Genel: {len(coco_general_frames)} sahne, not_cow kırpımları={coco_nc_counts}", flush=True)

    # 7. Aktif Öğrenme: Kullanıcının yerel geri bildirim deposundaki düzeltmeleri (varsa) otomatik eğitime dahil et
    print("[7/7] Yerel kullanıcı geri bildirim deposu kontrol ediliyor...", flush=True)
    fb_store = FeedbackStore()
    fb_added = 0
    lbl_to_cid = {"lying": 0, "standing": 1, "not_cow": 2}
    for fidx, entry in enumerate(fb_store.list_entries()):
        cid = lbl_to_cid.get(str(entry.get("corrected_label", "")).lower())
        crop_rel = entry.get("crop_file")
        if cid is None or not crop_rel:
            continue
        crop_path = fb_store.base_dir / crop_rel
        if not crop_path.is_file():
            continue
        samples.append(
            CropSample(
                image_path=str(crop_path),
                class_id=cid,
                domain="not_cow" if cid == 2 else "photo",
                split="train",
                box_norm=[0.0, 0.0, 1.0, 1.0],
                source_id=f"user_fb_{fidx:04d}",
            )
        )
        fb_added += 1
    print(f"  Kullanıcı geri bildiriminden eklenen kayıt: {fb_added}", flush=True)

    manifest = {
        "crop_samples": [asdict(s) for s in samples],
        "hamk_frames": hamk_frame_records,
        "commons_frames": commons_frame_records,
        "video_frames": video_frame_records,
        "uniquedata_frames": ud_records,
        "animals10_cows": animals_cows,
        "animals10_confusers": animals_confusers,
        "coco_general_frames": coco_general_frames,
    }
    manifest_path = work_dir / "prepared_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    counts = defaultdict(int)
    for s in samples:
        counts[f"{s.domain}_{s.split}_c{s.class_id}"] += 1
    print("Hazırlanan toplam kırpımlar (v2.3):", dict(sorted(counts.items())), flush=True)
    return manifest_path


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[1]
    prepare_all(root_dir, root_dir / "data" / "prepared_v2")
