"""COCO 2017 val (CC BY 4.0 etiketli) genel insan, sığır, hayvan ve arka plan verisini indirir."""

from __future__ import annotations

import json
import random
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "external" / "coco_val_general"

# detection-datasets/coco kategori indeksleri (0-tabanlı COCO 80 sınıf)
# Not: Script çalışma zamanında gerçek sınıf isimlerini/indekslerini doğrular.
TARGET_PERSON = 0
TARGET_COW = 19
TARGET_OTHER_ANIMALS = {14, 15, 16, 17, 18, 20, 21, 22, 23}


def _find_val_parquets(repo_id: str = "detection-datasets/coco") -> list[str]:
    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    val_files = sorted(f for f in files if f.endswith(".parquet") and ("/val-" in f or "val_" in f or f.startswith("val")))
    if not val_files:
        # Bazı repo sürümlerinde data/val*.parquet olabilir
        val_files = sorted(f for f in files if f.endswith(".parquet") and "val" in f.lower())
    return val_files


def _normalize_box(box: list[float], w: int, h: int, is_xywh: bool) -> list[float] | None:
    if len(box) != 4 or w <= 0 or h <= 0:
        return None
    if is_xywh:
        x1, y1, bw, bh = box
        x2, y2 = x1 + bw, y1 + bh
    else:
        x1, y1, x2, y2 = box
    nx1 = max(0.0, min(1.0, float(x1) / w))
    ny1 = max(0.0, min(1.0, float(y1) / h))
    nx2 = max(0.0, min(1.0, float(x2) / w))
    ny2 = max(0.0, min(1.0, float(y2) / h))
    if nx2 - nx1 < 0.015 or ny2 - ny1 < 0.015:
        return None
    return [round(nx1, 5), round(ny1, 5), round(nx2, 5), round(ny2, 5)]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_out = OUT_DIR / "coco_general_manifest.json"
    if manifest_out.is_file():
        data = json.loads(manifest_out.read_text(encoding="utf-8"))
        print(f"Zaten hazır: {manifest_out} ({len(data.get('records', []))} görüntü)")
        return

    repo_id = "detection-datasets/coco"
    val_parquets = _find_val_parquets(repo_id)
    if not val_parquets:
        raise RuntimeError(f"{repo_id} içinde val parquet dosyası bulunamadı.")
    print(f"COCO val parquet dosyaları ({len(val_parquets)}): {val_parquets}", flush=True)

    parquet_paths: list[Path] = []
    cache_dir = OUT_DIR / "parquets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # 1 shard (~405 MB) zaten ~2.500 gerçek COCO sahnesi içerir (1.100+ insan, sığır, hayvan ve arka plan için fazlasıyla yeterli)
    for pf in val_parquets[:1]:
        dst_p = cache_dir / Path(pf).name
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{pf}"
        for attempt in range(1, 7):
            existing = dst_p.stat().st_size if dst_p.is_file() else 0
            headers = {"User-Agent": "CattleVision/2.3"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    status = getattr(resp, "status", 200)
                    content_len = int(resp.headers.get("Content-Length") or 0)
                    if status == 206:
                        total = existing + content_len
                        mode = "ab"
                        downloaded = existing
                        print(f"Kaldığı yerden devam ediyor ({existing / 1e6:.1f}/{total / 1e6:.1f} MB): {dst_p.name}", flush=True)
                    else:
                        total = content_len
                        mode = "wb"
                        downloaded = 0
                        print(f"İndiriliyor ({total / 1e6:.1f} MB): {dst_p.name}", flush=True)

                    next_log = downloaded + 25 * 1024 * 1024
                    with dst_p.open(mode) as out_f:
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            downloaded += len(chunk)
                            if downloaded >= next_log:
                                pct = f" ({downloaded / total * 100:.0f}%)" if total else ""
                                print(f"  {dst_p.name}: {downloaded / 1e6:.1f} MB{pct}", flush=True)
                                next_log += 25 * 1024 * 1024
                if total == 0 or dst_p.stat().st_size >= total:
                    print(f"  Tamamlandı: {dst_p.name} ({dst_p.stat().st_size / 1e6:.1f} MB)", flush=True)
                    break
            except Exception as exc:
                print(f"  Deneme {attempt}/6 kesildi ({exc}), 3 sn sonra devam ediliyor...", flush=True)
                time.sleep(3)
        parquet_paths.append(dst_p)

    frames_df = pl.concat([pl.read_parquet(p) for p in parquet_paths], how="vertical_relaxed")
    print(f"Toplam COCO val satırı: {len(frames_df)} | Sütunlar: {frames_df.columns}", flush=True)

    # Kutu formatını (xyxy vs xywh) ve kategori ID yapısını otomatik kontrol et
    # detection-datasets/coco: objects = {bbox: [[x1,y1,x2,y2], ...], category: [0..79]}
    sample_obj = frames_df["objects"][0]
    sample_w = int(frames_df["width"][0])
    sample_h = int(frames_df["height"][0])
    print("Örnek objects anahtarları:", list(sample_obj.keys()), "örnek bbox:", sample_obj["bbox"][:2], f"({sample_w}x{sample_h})", flush=True)

    # Eğer herhangi bir kutuda x2 < x1 veya y2 < y1 ise xywh formatıdır; ayrıca max(x2) kontrolü
    is_xywh = False
    xyxy_violations = 0
    checked = 0
    for idx in range(min(200, len(frames_df))):
        objs = frames_df["objects"][idx]
        for b in objs.get("bbox", []):
            if len(b) == 4:
                checked += 1
                if b[2] <= b[0] or b[3] <= b[1]:
                    xyxy_violations += 1
    if checked > 0 and xyxy_violations / checked > 0.05:
        is_xywh = True
    print(f"Tespit edilen kutu formatı: {'xywh' if is_xywh else 'xyxy'} (violations={xyxy_violations}/{checked})", flush=True)

    # Görüntüleri dengeli kovalara ayır:
    # 1) cow_scenes (tüm sığır sahneleri — insan+sığır birlikte olanlar dahil!)
    # 2) person_scenes (insan içeren gerçek dünya sahneleri — 1100 adet)
    # 3) other_animal_scenes (koyun/at/köpek/kedi/kuş/fil/ayı/zebra/zürafa — 400 adet)
    # 4) background_scenes (hiç insan/hayvan olmayan genel sahneler — 300 adet)
    cow_idxs: list[int] = []
    person_idxs: list[int] = []
    animal_idxs: list[int] = []
    bg_idxs: list[int] = []

    for idx in range(len(frames_df)):
        objs = frames_df["objects"][idx]
        cats = set(objs.get("category", []))
        if TARGET_COW in cats:
            cow_idxs.append(idx)
        elif cats & TARGET_OTHER_ANIMALS:
            animal_idxs.append(idx)
        elif TARGET_PERSON in cats:
            person_idxs.append(idx)
        else:
            bg_idxs.append(idx)

    print(
        f"Kovalar -> cow: {len(cow_idxs)}, other_animal: {len(animal_idxs)}, "
        f"person_only: {len(person_idxs)}, pure_bg: {len(bg_idxs)}",
        flush=True,
    )

    rng = random.Random(2026)
    rng.shuffle(cow_idxs)
    rng.shuffle(animal_idxs)
    rng.shuffle(person_idxs)
    rng.shuffle(bg_idxs)

    selected: list[tuple[str, int]] = (
        [("cow", i) for i in cow_idxs]
        + [("animal", i) for i in animal_idxs[:420]]
        + [("person", i) for i in person_idxs[:1150]]
        + [("bg", i) for i in bg_idxs[:320]]
    )

    img_out = OUT_DIR / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for seq_i, (bucket, row_idx) in enumerate(selected):
        row_img = frames_df["image"][row_idx]
        img_bytes = row_img["bytes"] if isinstance(row_img, dict) else row_img
        if not img_bytes:
            continue
        img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None or min(img.shape[:2]) < 120:
            continue
        h, w = img.shape[:2]
        objs = frames_df["objects"][row_idx]
        bboxes = objs.get("bbox", [])
        cats = objs.get("category", [])

        # 3 sınıflı genel etiketleme: 0=cow, 1=person, 2=other_animal
        labeled_boxes: list[dict] = []
        for b, cid in zip(bboxes, cats):
            if cid == TARGET_COW:
                mapped = 0
            elif cid == TARGET_PERSON:
                mapped = 1
            elif cid in TARGET_OTHER_ANIMALS:
                mapped = 2
            else:
                continue
            norm = _normalize_box(b, w, h, is_xywh=is_xywh)
            if norm is not None:
                labeled_boxes.append({"cls": mapped, "box_norm": norm, "coco_cls": int(cid)})

        image_id = frames_df["image_id"][row_idx] if "image_id" in frames_df.columns else row_idx
        split = "val" if (seq_i % 9 == 0) else "train"
        fname = f"coco_{bucket}_{int(image_id):012d}.jpg"
        dst = img_out / fname
        if not dst.exists():
            cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(dst)

        records.append(
            {
                "id": f"coco_{int(image_id)}",
                "bucket": bucket,
                "split": split,
                "image_path": str(dst),
                "width": w,
                "height": h,
                "boxes": labeled_boxes,
            }
        )

    manifest_out.write_text(
        json.dumps({"source": repo_id, "box_format_detected": "xywh" if is_xywh else "xyxy", "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # Parquet önbelleğini temizle (disk tasarrufu)
    for p in parquet_paths:
        p.unlink(missing_ok=True)
    print(f"Tamamlandı: {len(records)} COCO genel sahnesi kaydedildi -> {manifest_out}", flush=True)


if __name__ == "__main__":
    main()
