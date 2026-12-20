"""Resmi COCO 2017 train icinden YALNIZCA sigir (cow) iceren goruntuleri ve iscrowd=0 siki kutulari indirir.

Kota dostu tasarim (~550 MB toplam):
- 18 GB COCO train arsivini INDIRMEZ.
- Sadece annotations_trainval2017.zip (~241 MB) indirir, icinden `instances_train2017.json` okur.
- Sadece en az 1 `cow` (category_id=21) iceren ~1.968 goruntuyu coklu is parcacigiyla (`images.cocodataset.org`) ceker (~300 MB).
- `iscrowd == 1` birlesik/grup kutularini KESINLIKLE dislar (3 inegi tek kutu ogretmemek icin!).
- Ayni sahnedeki `person` (1) ve `other_animal` (16..25) kutularini da (iscrowd=0) korur.
"""

from __future__ import annotations

import json
import random
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "external" / "coco_train_cows"
ANNOT_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

# Resmi COCO 2017 category_id'leri (1-tabanli, 80 sinif ama ID'ler 1..90 arasi boslukludur!)
COCO_CAT_PERSON = 1
COCO_CAT_COW = 21
COCO_CAT_OTHER_ANIMALS = {16, 17, 18, 19, 20, 22, 23, 24, 25}  # bird, cat, dog, horse, sheep, elephant, bear, zebra, giraffe


def _download_resumable(url: str, dst: Path, label: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 8):
        existing = dst.stat().st_size if dst.is_file() else 0
        headers = {"User-Agent": "CattleVision/2.4"}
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
                    print(f"{label}: kaldigi yerden devam ({existing/1e6:.1f}/{total/1e6:.1f} MB)", flush=True)
                else:
                    total = content_len
                    mode = "wb"
                    downloaded = 0
                    print(f"{label}: indiriliyor ({total/1e6:.1f} MB)...", flush=True)

                next_log = downloaded + 25 * 1024 * 1024
                with dst.open(mode) as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if downloaded >= next_log:
                            pct = f" ({downloaded / total * 100:.0f}%)" if total else ""
                            print(f"  {label}: {downloaded/1e6:.1f} MB{pct}", flush=True)
                            next_log += 25 * 1024 * 1024
            if total == 0 or dst.stat().st_size >= total:
                print(f"  {label} tamamlandi ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
                return
        except Exception as exc:
            print(f"  {label} deneme {attempt}/7 kesildi ({exc}), 3 sn bekleniyor...", flush=True)
            time.sleep(3)
    raise RuntimeError(f"{label} indirilemedi: {url}")


def _fetch_one_image(url: str, dst: Path) -> bool:
    if dst.is_file() and dst.stat().st_size > 2048:
        return True
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CattleVision/2.4"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            if len(data) < 2048:
                continue
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None or min(img.shape[:2]) < 120:
                return False
            dst.write_bytes(data)
            return True
        except Exception:
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))
    return False


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_out = OUT_DIR / "coco_train_cows_manifest.json"
    if manifest_out.is_file():
        data = json.loads(manifest_out.read_text(encoding="utf-8"))
        print(f"Zaten hazir: {manifest_out} ({len(data.get('records', []))} goruntu)", flush=True)
        return

    annot_zip = OUT_DIR / "annotations_trainval2017.zip"
    inst_json = OUT_DIR / "instances_train2017.json"

    if not inst_json.is_file():
        _download_resumable(ANNOT_ZIP_URL, annot_zip, "COCO annotations_trainval2017.zip")
        print("instances_train2017.json cikartiliyor...", flush=True)
        with zipfile.ZipFile(annot_zip, "r") as zf:
            with zf.open("annotations/instances_train2017.json") as src, inst_json.open("wb") as dst:
                while True:
                    buf = src.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    dst.write(buf)
        # Zip dosyasini sil (250 MB disk tasarrufu)
        annot_zip.unlink(missing_ok=True)

    print("instances_train2017.json okunuyor ve cow sahneleri filtreleniyor...", flush=True)
    coco = json.loads(inst_json.read_text(encoding="utf-8"))

    # Kategori ID dogrulamasi
    cat_names = {c["id"]: c["name"] for c in coco["categories"]}
    assert cat_names.get(COCO_CAT_COW) == "cow", f"Beklenmeyen cow cat id: {cat_names.get(COCO_CAT_COW)}"
    assert cat_names.get(COCO_CAT_PERSON) == "person", f"Beklenmeyen person cat id: {cat_names.get(COCO_CAT_PERSON)}"

    images_by_id = {int(im["id"]): im for im in coco["images"]}
    anns_by_img: dict[int, list[dict]] = {}
    crowd_cow_imgs: set[int] = set()
    cow_img_ids: set[int] = set()

    for ann in coco["annotations"]:
        img_id = int(ann["image_id"])
        cid = int(ann["category_id"])
        iscrowd = int(ann.get("iscrowd", 0))
        if cid == COCO_CAT_COW:
            if iscrowd:
                crowd_cow_imgs.add(img_id)
                continue
            cow_img_ids.add(img_id)
            anns_by_img.setdefault(img_id, []).append(ann)
        elif cid == COCO_CAT_PERSON or cid in COCO_CAT_OTHER_ANIMALS:
            if not iscrowd:
                anns_by_img.setdefault(img_id, []).append(ann)

    # iscrowd=1 sigir iceren goruntuleri tamamen cikar (etiketsiz kalabalik sigir kalintisi olmasin!)
    clean_ids = sorted(cow_img_ids - crowd_cow_imgs)
    print(
        f"COCO train2017 cow sahneleri: toplam={len(cow_img_ids)}, "
        f"iscrowd dislanan={len(cow_img_ids & crowd_cow_imgs)}, temiz={len(clean_ids)}",
        flush=True,
    )

    img_dir = OUT_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Indirilecek listeyi hazirla
    tasks: list[tuple[int, str, Path]] = []
    for img_id in clean_ids:
        im = images_by_id[img_id]
        url = im.get("coco_url") or f"http://images.cocodataset.org/train2017/{im['file_name']}"
        dst = img_dir / f"coco_tr_{img_id:012d}.jpg"
        tasks.append((img_id, url, dst))

    ok_ids: set[int] = set()
    done = 0
    failed = 0
    lock = threading.Lock()
    t0 = time.perf_counter()

    print(f"{len(tasks)} COCO train sigir goruntusu 16 is parcacigiyla indiriliyor...", flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {pool.submit(_fetch_one_image, url, dst): img_id for img_id, url, dst in tasks}
        for fut in as_completed(futs):
            img_id = futs[fut]
            success = False
            try:
                success = fut.result()
            except Exception:
                success = False
            with lock:
                done += 1
                if success:
                    ok_ids.add(img_id)
                else:
                    failed += 1
                if done % 200 == 0 or done == len(tasks):
                    mb = sum(p.stat().st_size for p in img_dir.glob("*.jpg")) / 1e6
                    dt = time.perf_counter() - t0
                    print(
                        f"  [{done}/{len(tasks)}] basarili={len(ok_ids)}, basarisiz={failed}, "
                        f"boyut={mb:.1f} MB ({dt:.0f} sn)",
                        flush=True,
                    )

    # Manifest olustur (rastgele ama deterministik %8 val / %92 train bolmesi)
    rng = random.Random(202604)
    ordered_ok = sorted(ok_ids)
    rng.shuffle(ordered_ok)

    records: list[dict] = []
    total_cow_boxes = 0
    multi_cow_imgs = 0
    for seq_i, img_id in enumerate(ordered_ok):
        im = images_by_id[img_id]
        w = int(im["width"])
        h = int(im["height"])
        if w <= 0 or h <= 0:
            continue
        dst = img_dir / f"coco_tr_{img_id:012d}.jpg"
        if not dst.is_file():
            continue

        boxes_out: list[dict] = []
        n_cows = 0
        for ann in anns_by_img.get(img_id, []):
            cid = int(ann["category_id"])
            if cid == COCO_CAT_COW:
                mapped = 0
            elif cid == COCO_CAT_PERSON:
                mapped = 1
            elif cid in COCO_CAT_OTHER_ANIMALS:
                mapped = 2
            else:
                continue
            bx, by, bw, bh = ann["bbox"]
            nx1 = max(0.0, min(1.0, float(bx) / w))
            ny1 = max(0.0, min(1.0, float(by) / h))
            nx2 = max(0.0, min(1.0, float(bx + bw) / w))
            ny2 = max(0.0, min(1.0, float(by + bh) / h))
            if (nx2 - nx1) < 0.015 or (ny2 - ny1) < 0.015:
                continue
            boxes_out.append({"cls": mapped, "box_norm": [round(nx1, 5), round(ny1, 5), round(nx2, 5), round(ny2, 5)]})
            if mapped == 0:
                n_cows += 1

        if n_cows == 0:
            continue
        total_cow_boxes += n_cows
        if n_cows >= 2:
            multi_cow_imgs += 1

        split = "val" if (seq_i % 12 == 0) else "train"
        records.append(
            {
                "id": f"cocotr_{img_id}",
                "split": split,
                "image_path": str(dst),
                "width": w,
                "height": h,
                "cow_count": n_cows,
                "boxes": boxes_out,
            }
        )

    manifest_out.write_text(
        json.dumps(
            {
                "source": "COCO 2017 train2017 (CC BY 4.0, iscrowd=0)",
                "total_images": len(records),
                "multi_cow_images": multi_cow_imgs,
                "total_cow_boxes": total_cow_boxes,
                "records": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    # Dev instances_train2017.json dosyasini temizle (~470 MB disk tasarrufu)
    inst_json.unlink(missing_ok=True)
    print(
        f"TAMAMLANDI: {len(records)} goruntu ({multi_cow_imgs} coklu-inek sahnesi, "
        f"{total_cow_boxes} siki bireysel sigir kutusu) -> {manifest_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
