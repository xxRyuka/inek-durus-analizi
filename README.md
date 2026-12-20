# CattleVision · Sığır Duruş ve Davranış Analizi Platformu (v2.4)

**CattleVision**, fotoğraf, video ve canlı kamera (Webcam / RTSP IP ahır kamerası / Ahır Video Simülasyonu) akışlarındaki tüm sığırları **otomatik tespit eden**, 3 sınıflı (`cow` / `person` / `other_animal`) dedektör + 3 sınıflı (`Yatıyor` / `Ayakta` / `Sığır Değil` veto) sınıflandırıcı ile yanlış alarmları süzen, **ByteTrack (Onay Kapılı) + Görsel Re-ID** ile takip eden modüler bir görüntü işleme motoru (Python SDK + CLI) ve PySide6 (Qt 6) masaüstü uygulamasıdır.

> **1. Kilometre Taşı (Aktif — v2.3):** 3 sınıflı dedektör + 3 sınıflı veto sınıflandırıcıları (`Hassas` / `Hızlı`), IoS çift-kutu bastırma, GPU DirectML (`13–21 FPS`), sıfır-gecikmeli RTSP, bağımsız `CattleVisionEngine` SDK ve profesyonel masaüstü UX.  
> **2. Kilometre Taşı (Mimari Hazır):** `BehaviorAnalyzer` protokolü ve takip bazlı kare tamponu çekirdek boru hattına entegredir.

---

## Hızlı Başlangıç

```powershell
# Not: ONNX modelleri Git LFS ile saklanır (ilk klonlamada modelleri çekmek için):
git lfs pull

# Çalışma zamanı bağımlılıklarını kur (Windows'ta GPU DirectML dahildir, PyTorch gerekmez)
uv sync

# Masaüstü uygulamasını başlat
uv run cattle-vision
```

### Python SDK (Sürü Yönetim Sistemi Entegrasyonu için)

```python
from cattle_vision import CattleVisionEngine

engine = CattleVisionEngine(profile="fast", provider="auto")  # "accurate" veya "fast"
report = engine.analyze_video("test_medya/03_videolar_gercek/ahir_coklu_kamera_02.mp4")
print(report.to_dict()["summary"])
```

### Komut Satırı (CLI)

```powershell
# Tek fotoğraf analizi (otomatik tespit + PNG/JSON çıktı)
uv run cattle-vision-cli image evaluation/photos/N006.jpg -o sonuc.png -r rapor.json

# Hızlı profil ile video analizi (ByteTrack Re-ID + MP4 + CSV rapor)
uv run cattle-vision-cli --profile fast video test_medya/03_videolar_gercek/ahir_coklu_kamera_02.mp4 -o sonuc.mp4 -r rapor.csv

# Toplu klasör analizi
uv run cattle-vision-cli batch test_medya/02_ahir_coklu_inek --csv suru_ozeti.csv
```

---

## Uygulama Özellikleri (PySide6 / Qt 6)

- **Analiz Stüdyosu:** Sürükle-bırak, **klasör içi Önceki / Sonraki dosya gezintisi (`PgUp/PgDn`)**, **Örnekler / Son Açılanlar** menüsü, tekerlek ile `Zoom/Pan`, **Seçili Sığır Yakın Plan Denetçisi (Crop Inspector)**, **Orijinal / Analiz karşılaştırma (`B`)**, **İzleme Alanı (`Watch Zone`)** çizimi, **Duruş Filtre Çubuğu (`Tümü / Ayakta / Yatıyor / Belirsiz`)**, yalnızca Güven eşiği değişince **0 ms anlık yeniden etiketleme**, sağ tıkla yerel geri bildirim düzeltme, **hover ipuçlu Zaman Çizelgesi**, JSON/CSV & MP4/PNG dışa aktarımı ve Toast bildirimleri.
- **Toplu Analiz:** Dosya/klasör sürükle-bırak kuyruğu, canlı 4'lü KPI şeridi, özet CSV ve satıra çift tıklayınca **önbellekten anında Stüdyo'da açma**.
- **Canlı Kamera İzleme:** **Sıfır gecikmeli (`LatestFrameStream`)** Webcam / otomatik yeniden bağlanmalı RTSP IP ahır kamerası ve **Ahır Videosu Simülasyonu**; canlı akışta tıklanabilir Kırpım Denetçisi, kayan zaman çizelgesi ve kare kaydetme.
- **Ayarlar ve Modeller:** Yeniden başlatmadan canlı **Hassas / Hızlı profil** ve **GPU DirectML / CPU** değiştirme, `Sığır Değil` veto eşiği, `IoS` çift-kutu bastırma, takip onay eşiği, yerel geri bildirim klasörü açma / son kaydı geri alma ve açılışta sessiz GPU ön-ısıtma.

---

## Mimari Yapı (Temiz Katmanlı / Ports & Adapters)

Bağımlılıklar yalnızca içe doğru akar; `domain`, `core` ve `ui` katman sınırları AST testleriyle kilitlidir (`ui/` katmanı `cv2` veya `infrastructure` iç detaylarını asla doğrudan import etmez):

```text
src/cattle_vision/
├── domain/                 # Saf Python veri modelleri, config şemaları ve olaylar (0 harici bağımlılık)
├── core/                   # Soyut arayüzler (CowDetector, PostureClassifier, BehaviorAnalyzer, ObjectTracker, FrameRenderer, ReportExporter)
├── infrastructure/         # ONNX DirectML/CPU, 3-sınıf YOLO + IoS NMS, ByteTrack + Re-ID, LatestFrameStream, Pillow çizici, JSON/CSV, FeedbackStore, Rotating Log
├── application/            # AnalysisPipeline (not_cow veto + histerezis + Watch Zone), MediaAnalysisService ve Composition Root
├── ui/                     # PySide6 (Qt 6) masaüstü arayüzü (Analiz Stüdyosu, Toplu Analiz, Canlı Kamera, Ayarlar)
├── sdk.py                  # Harici sistemler için sade CattleVisionEngine Python SDK
└── cli.py                  # Komut satırı arayüzü
```

---

## Model Mimarisi (v2.4.0), GPU Hızı ve Bağımsız Test Sonuçları

Tüm eğitim kaynakları açık ve ticari kullanıma uygun lisanslara sahiptir (COCO 2017 `train2017` `1.833` temiz `iscrowd=0` sığır sahnesi / `6.075` bireysel kutu, HAMK CC BY 4.0, CattleBehaviours6 1.762 klip CC BY 4.0, UniqueData 1.031 mera kutusu, COCO 2017 val 1.935 genel insan/hayvan/arka plan sahnesi, Rapidata/Animals-10, COCO128 ve Wikimedia Commons):

1. **Dedektör (`models/cow_detector.onnx`, 80,5 MB):** **3-sınıflı (`0: cow`, `1: person`, `2: other_animal`)** **`YOLO11m @ 800×800`** (`Sığır val mAP50: %91,2`, `Diğer Hayvan: %77,9`, `İnsan: %69,4`) + karıştırıcı marjı + kalabalık `nms_iou=0.60` + **Birleşik Grup Kutusu Reddi + IoS çift-kutu bastırma**.
2. **Hassas Profil (`models/posture_classifier.onnx`, 106,2 MB):** **3-sınıflı (`lying`, `standing`, `not_cow`)** + çift çıktılı (`logits` + `768-D` Re-ID embedding) **ImageNet-22k ConvNeXt-Tiny** (`T=0.807`, `not_cow` val F1 `%99,6`).
3. **Hızlı Profil (`models/posture_fast.onnx`, 15,3 MB):** **3-sınıflı (`lying`, `standing`, `not_cow`)** + çift çıktılı (`logits` + `1280-D` Re-ID embedding) **EfficientNet-B0** (`T=0.787`, `not_cow` val F1 `%98,9`).

### Hız Ölçümü (15 İnekli Yoğun Ahır Karesi — GPU DirectML, Isınmış Medyan)

| Profil | Gecikme (`DmlExecutionProvider`) | Kare Hızı |
| --- | --- | --- |
| **Hassas (`YOLO11m@800` + `ConvNeXt-Tiny`)** | **`55,9 ms`** | **`17,9 FPS`** |
| **Hızlı (`YOLO11m@800` + `EfficientNet-B0`)** | **`61,2 ms`** | **`16,3 FPS`** |

### Bağımsız Test Setleri ([evaluation/benchmark_v2.json](evaluation/benchmark_v2.json))

| Bağımsız Test Seti | v2.3 (`YOLO11s@640`) | **v2.4 (`YOLO11m@800`)** |
| --- | --- | --- |
| **25 Yeni Çoklu-İnek Ahır/Sürü Fotosu** | `72` bireysel sığır | **`149` bireysel sığır (`+%107`)** |
| **97 Yeni Wikimedia Fotoğrafı (Tam Otomatik)** | Tespit `%91,8` (`89/97`) · Doğruluk `%98,9` | **Tespit `%94,9` (`92/97`) · Doğruluk `%98,9` (Ayakta `%100`)** |
| **HAMK Ahır Testi (1.402 sığır, Tam Otomatik)** | Tespit `%86,9` · Doğruluk `%99,0` | **Tespit `%86,8` · Doğruluk `%98,9` (Yatıyor `%99,7`)** |
| **24 Yeni Video Klibi (Otomatik — Hızlı / Hassas)** | `%100,0` / `%91,7` | **`%95,8` / `%87,5` (Tam Kare `%91,7`)** |
| **Sentetik Negatif (4 görsel)** | Geçti (`0/4` FP) | **Geçti (`0/4` FP)** |
| **İnsan + Sığır Videosu (`internet_video_04`)** | `0` insan FP · `izler: 5` | **`0` insan FP · `izler: 3`** |

---

## Yeniden Eğitim, Test ve Windows Kurulum Paketi

```powershell
# Eğitim + geliştirme bağımlılıkları
uv sync --group dev --group train

# Tüm testler (21 test: 5 AST mimari kuralı, IoS NMS, not_cow veto, ByteTrack Re-ID, ONNX profiller, SDK, headless Qt)
uv run pytest -v

# Windows dağıtım paketi ve Inno Setup kurucusu
./build_windows.ps1
iscc installer/CattleVision.iss
```

## Dokümantasyon
- [Mimari ve Görüntü İşleme Sunum Rehberi](docs/MIMARI_VE_SUNUM_REHBERI.md)
- [A'dan Z'ye İşlev Analizi ve Yol Haritası](docs/PROJE_ISLEV_ANALIZI_VE_YOL_HARITASI.md)
- [Sprint Planı](docs/SPRINT_PLAN.md)
