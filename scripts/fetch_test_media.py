"""Test amaçlı açık lisanslı (CC0/CC-BY) yeni sığır fotoğraf, video ve negatif görsellerini indirir.

Wikimedia Commons hız limitlerine saygılı biçimde standart önbellek genişliği (960px)
ve sıralı bekleme aralığı kullanır.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from html import unescape
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np

API = "https://commons.wikimedia.org/w/api.php?"
# Wikimedia standart bot/araştırma User-Agent formatı
AGENT = "CattleVisionEvaluation/2.0 (https://github.com/xxRyuka; contact: research@example.org) python-urllib"

PHOTO_QUERIES = [
    ("search", '"dairy cows" barn filetype:bitmap', 8, "ahir"),
    ("search", '"cows in barn" filetype:bitmap', 8, "ahir"),
    ("search", '"herd of cows" pasture filetype:bitmap', 8, "suru"),
    ("search", '"cows grazing" meadow filetype:bitmap', 8, "mera"),
    ("search", '"cow lying" grass OR field filetype:bitmap', 8, "yatan"),
    ("search", '"cattle resting" OR "cows lying" filetype:bitmap', 8, "yatan"),
    ("search", '"holstein cow" standing filetype:bitmap', 8, "ayakta"),
]

VIDEO_QUERIES = [
    ("search", '"cows" OR "cow" grazing OR pasture filetype:video', 8, "mera_video"),
    ("search", '"cattle" OR "dairy cow" filetype:video', 8, "sigir_video"),
]

NEGATIVE_QUERIES = [
    ("search", '"sheep grazing" pasture -cow -cattle filetype:bitmap', 4, "koyun"),
    ("search", '"horse" pasture -cow -cattle filetype:bitmap', 4, "at"),
    ("search", '"empty barn" interior -cow filetype:bitmap', 3, "bos_ahir"),
    ("search", '"green meadow" landscape -cow -cattle filetype:bitmap', 4, "bos_mera"),
]


def _http_get(url: str, timeout: int = 30, pause: float = 0.7) -> bytes:
    for attempt in range(4):
        try:
            time.sleep(pause)
            req = Request(url, headers={"User-Agent": AGENT})
            with urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except HTTPError as exc:
            if exc.code == 429 and attempt < 3:
                wait = 4.0 * (attempt + 1)
                print(f"    [429 bekleme: {wait:.0f}s]", flush=True)
                time.sleep(wait)
                continue
            raise
        except (OSError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2.0 + attempt)
    raise RuntimeError("HTTP isteği başarısız")


def _clean_html(metadata: dict, key: str) -> str:
    raw = metadata.get(key, {}).get("value", "")
    return unescape(re.sub(r"<[^>]+>", "", str(raw))).strip()


def _is_open_license(license_name: str) -> bool:
    if not license_name:
        return False
    low = license_name.upper()
    if "NC" in low or "ND" in low:
        return False
    return low.startswith(("CC BY", "CC0", "PUBLIC DOMAIN", "PD"))


def _query_wikimedia_images(
    queries: list[tuple[str, str, int, str]],
    seen_titles: set[str],
    target_total: int,
    width: int = 960,  # Wikimedia resmi standart önbellek boyutu
) -> list[dict]:
    items: list[dict] = []
    for _method, query, limit, tag in queries:
        if len(items) >= target_total:
            break
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": "6",
            "gsrlimit": "40",
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
            "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist",
            "iiurlwidth": str(width),
            "format": "json",
            "formatversion": "2",
        }
        try:
            data = json.loads(_http_get(API + urlencode(params), pause=0.4))
        except Exception as exc:
            print(f"  [Sorgu atlandı] {query}: {exc}", flush=True)
            continue

        pages = data.get("query", {}).get("pages", [])
        accepted = 0
        for page in pages:
            title = page.get("title", "")
            if not title or title in seen_titles:
                continue
            info_list = page.get("imageinfo")
            if not info_list:
                continue
            info = info_list[0]
            mime = info.get("mime", "")
            if mime not in ("image/jpeg", "image/png"):
                continue
            w = int(info.get("width", 0))
            h = int(info.get("height", 0))
            if min(w, h) < 300:
                continue
            meta = info.get("extmetadata", {})
            lic = _clean_html(meta, "LicenseShortName")
            if not _is_open_license(lic):
                continue
            href = (info.get("thumburl") or info.get("url") or "").split("?")[0]
            if not href:
                continue

            seen_titles.add(title)
            items.append(
                {
                    "title": title,
                    "tag": tag,
                    "artist": _clean_html(meta, "Artist"),
                    "license": lic,
                    "page": info.get("descriptionurl", ""),
                    "url": href,
                    "mime": mime,
                }
            )
            accepted += 1
            if accepted >= limit or len(items) >= target_total:
                break
        print(f"  Sorgu '{query}' -> {accepted} aday", flush=True)
    return items


def _query_wikimedia_videos(
    queries: list[tuple[str, str, int, str]],
    seen_titles: set[str],
    target_total: int = 6,
) -> list[dict]:
    items: list[dict] = []
    for _method, query, limit, tag in queries:
        if len(items) >= target_total:
            break
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": "6",
            "gsrlimit": "40",
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
            "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist",
            "format": "json",
            "formatversion": "2",
        }
        try:
            data = json.loads(_http_get(API + urlencode(params), pause=0.5))
        except Exception as exc:
            print(f"  [Video sorgu atlandı] {query}: {exc}", flush=True)
            continue

        pages = data.get("query", {}).get("pages", [])
        accepted = 0
        for page in pages:
            title = page.get("title", "")
            if not title or title in seen_titles:
                continue
            info_list = page.get("imageinfo")
            if not info_list:
                continue
            info = info_list[0]
            mime = info.get("mime", "")
            size_bytes = int(info.get("size", 0))
            url = info.get("url", "")
            if not url or size_bytes < 200_000 or size_bytes > 18_000_000:
                continue
            if not (mime in ("video/webm", "video/mp4") or url.lower().endswith((".webm", ".mp4"))):
                continue
            meta = info.get("extmetadata", {})
            lic = _clean_html(meta, "LicenseShortName")
            if not _is_open_license(lic):
                continue

            seen_titles.add(title)
            items.append(
                {
                    "title": title,
                    "tag": tag,
                    "artist": _clean_html(meta, "Artist"),
                    "license": lic,
                    "page": info.get("descriptionurl", ""),
                    "url": url,
                    "size_mb": round(size_bytes / 1e6, 2),
                    "mime": mime,
                }
            )
            accepted += 1
            if accepted >= limit or len(items) >= target_total:
                break
        print(f"  Video sorgu '{query}' -> {accepted} aday", flush=True)
    return items


def _download_photo(item: dict, out_dir: Path, prefix: str, idx: int) -> dict | None:
    fname = f"{prefix}_{idx:02d}_{item['tag']}.jpg"
    dst = out_dir / fname
    try:
        raw = _http_get(item["url"], timeout=25, pause=0.8)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None or min(img.shape[:2]) < 240:
            return None
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            return None
        dst.write_bytes(enc.tobytes())
        return {
            **item,
            "file": str(dst.relative_to(out_dir.parent)),
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
        }
    except Exception as exc:
        print(f"  [Foto atlandı] {fname}: {exc}", flush=True)
        return None


def _download_video(item: dict, out_dir: Path, idx: int) -> dict | None:
    ext = ".mp4" if item["url"].lower().endswith(".mp4") else ".webm"
    fname = f"internet_video_{idx:02d}{ext}"
    dst = out_dir / fname
    try:
        raw = _http_get(item["url"], timeout=45, pause=1.5)
        dst.write_bytes(raw)
        cap = cv2.VideoCapture(str(dst))
        frames = 0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        while frames < 8:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            if w == 0:
                h, w = fr.shape[:2]
            frames += 1
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if frames < 5 or min(w, h) < 160:
            dst.unlink(missing_ok=True)
            return None
        print(f"  [Video OK] {fname} ({w}x{h}, {fps:.1f} FPS, {item['size_mb']} MB)", flush=True)
        return {
            **item,
            "file": str(dst.relative_to(out_dir.parent)),
            "width": w,
            "height": h,
            "fps": round(fps, 2),
            "frames": total_frames,
        }
    except Exception as exc:
        dst.unlink(missing_ok=True)
        print(f"  [Video atlandı] {fname}: {exc}", flush=True)
        return None


def _build_barn_test_videos(hamk_test_dir: Path, out_dir: Path) -> list[dict]:
    """Eğitimde hiç kullanılmamış HAMK test kamera karelerinden gerçek çoklu-inekli ahır videoları oluşturur."""
    built: list[dict] = []
    if not hamk_test_dir.is_dir():
        return built
    for cam_id in ("02", "11"):
        pattern = re.compile(rf"^\d+_BarnCam-01-{cam_id}_frame_(\d+)_.*\.jpg$")
        matched: list[tuple[int, Path]] = []
        for p in hamk_test_dir.glob("*.jpg"):
            m = pattern.fullmatch(p.name)
            if m:
                matched.append((int(m[1]), p))
        matched.sort(key=lambda x: x[0])
        if len(matched) < 10:
            continue

        first = cv2.imdecode(np.fromfile(matched[0][1], np.uint8), cv2.IMREAD_COLOR)
        if first is None:
            continue
        h, w = first.shape[:2]
        ew, eh = w + w % 2, h + h % 2
        dst = out_dir / f"ahir_coklu_kamera_{cam_id}.mp4"
        writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (ew, eh))
        if not writer.isOpened():
            writer.release()
            continue
        written = 0
        for _fnum, fp in matched:
            fr = cv2.imdecode(np.fromfile(fp, np.uint8), cv2.IMREAD_COLOR)
            if fr is None:
                continue
            if fr.shape[1] != ew or fr.shape[0] != eh:
                fr = cv2.copyMakeBorder(fr, 0, eh - fr.shape[0], 0, ew - fr.shape[1], cv2.BORDER_REPLICATE)
            writer.write(fr)
            written += 1
        writer.release()
        print(f"  [Ahır Videosu OK] {dst.name} ({ew}x{eh}, {written} kare, 5.0 FPS)", flush=True)
        built.append(
            {
                "file": str(dst.relative_to(out_dir.parent)),
                "source": f"HAMK Test Camera BarnCam-01-{cam_id}",
                "width": ew,
                "height": eh,
                "fps": 5.0,
                "frames": written,
                "license": "CC BY 4.0 (HAMK)",
            }
        )
    return built


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_root = root / "test_medya"
    if out_root.exists():
        shutil.rmtree(out_root)

    d_photos = out_root / "01_fotograflar_yeni"
    d_barn = out_root / "02_ahir_coklu_inek"
    d_videos = out_root / "03_videolar_gercek"
    d_neg = out_root / "04_negatif_test_ineksiz"
    for d in (d_photos, d_barn, d_videos, d_neg):
        d.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    for name in ("commons.json", "fresh.json"):
        p = root / "evaluation" / name
        if p.is_file():
            for row in json.loads(p.read_text(encoding="utf-8")).get("samples", []):
                if row.get("title"):
                    seen.add(row["title"])

    print("[1/4] Wikimedia Commons'tan yeni 960px sığır fotoğrafları indiriliyor...", flush=True)
    photo_candidates = _query_wikimedia_images(PHOTO_QUERIES, seen, target_total=32, width=960)
    downloaded_photos: list[dict] = []
    for idx, item in enumerate(photo_candidates, start=1):
        res = _download_photo(item, d_photos, "yeni", idx)
        if res is not None:
            downloaded_photos.append(res)
    print(f"-> {len(downloaded_photos)} yeni fotoğraf indirildi.", flush=True)

    print("[2/4] HAMK bağımsız test kameralarından 20 çoklu-inekli ahır karesi kopyalanıyor...", flush=True)
    hamk_test_dir = root / "data" / "prepared_v2" / "hamk_frames" / "test"
    hamk_copied = []
    if hamk_test_dir.is_dir():
        all_hamk = sorted(hamk_test_dir.glob("*.jpg"))
        if all_hamk:
            idxs = np.linspace(0, len(all_hamk) - 1, min(20, len(all_hamk))).astype(int)
            for n, i in enumerate(idxs, start=1):
                src = all_hamk[i]
                dst = d_barn / f"ahir_test_{n:02d}.jpg"
                shutil.copyfile(src, dst)
                hamk_copied.append({"file": str(dst.relative_to(out_root)), "source": src.name, "license": "CC BY 4.0 (HAMK)"})
    print(f"-> {len(hamk_copied)} çoklu-inekli ahır karesi kopyalandı.", flush=True)

    print("[3/4] Gerçek sığır videoları (internet + çoklu-inekli ahır + üst açı test klipleri) hazırlanıyor...", flush=True)
    downloaded_videos: list[dict] = []
    # (a) HAMK bağımsız test kameralarından çoklu-inekli ahır videoları
    downloaded_videos.extend(_build_barn_test_videos(hamk_test_dir, d_videos))

    # (b) Wikimedia Commons açık lisanslı sığır videoları
    video_candidates = _query_wikimedia_videos(VIDEO_QUERIES, seen, target_total=6)
    for idx, item in enumerate(video_candidates, start=1):
        res = _download_video(item, d_videos, idx)
        if res is not None:
            downloaded_videos.append(res)

    # (c) Bağımsız üst-açı test kliplerinden 6 dengeli örnek (3 yatıyor + 3 ayakta)
    for cid, label in (
        ("V001", "yatiyor"), ("V004", "yatiyor"), ("V009", "yatiyor"),
        ("V014", "ayakta"), ("V018", "ayakta"), ("V021", "ayakta"),
    ):
        src = root / "evaluation" / "clips" / f"{cid}.mp4"
        if src.is_file():
            dst = d_videos / f"ust_aci_{cid}_{label}.mp4"
            shutil.copyfile(src, dst)
            downloaded_videos.append({"file": str(dst.relative_to(out_root)), "source": f"CattleBehaviours6/{cid}", "license": "CC BY 4.0"})
    print(f"-> Toplam {len(downloaded_videos)} video hazırlandı.", flush=True)

    print("[4/4] İneksiz negatif test fotoğrafları (at, koyun, boş ahır/mera) indiriliyor...", flush=True)
    neg_candidates = _query_wikimedia_images(NEGATIVE_QUERIES, seen, target_total=12, width=960)
    downloaded_neg: list[dict] = []
    for idx, item in enumerate(neg_candidates, start=1):
        res = _download_photo(item, d_neg, "negatif", idx)
        if res is not None:
            downloaded_neg.append(res)
    print(f"-> {len(downloaded_neg)} negatif test fotoğrafı indirildi.", flush=True)

    manifest = {
        "counts": {
            "01_fotograflar_yeni": len(downloaded_photos),
            "02_ahir_coklu_inek": len(hamk_copied),
            "03_videolar_gercek": len(downloaded_videos),
            "04_negatif_test_ineksiz": len(downloaded_neg),
        },
        "photos": downloaded_photos,
        "barn_frames": hamk_copied,
        "videos": downloaded_videos,
        "negatives": downloaded_neg,
    }
    (out_root / "kaynaklar.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nÖZET:", json.dumps(manifest["counts"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
