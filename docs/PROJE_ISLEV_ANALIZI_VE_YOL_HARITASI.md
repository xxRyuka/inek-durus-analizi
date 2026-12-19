# CattleVision (v2.3.0) — A'dan Z'ye İşlev Analizi ve Geliştirme Yol Haritası

> **Kapsam:** Bu rapor, CattleVision projesinin v2.3.0 itibarıyla sahip olduğu tüm işlevleri, bağımsız test performansını, dürüst teknik sınırlarını ve ürünü "nihai ticari platform" seviyesine taşıyacak geliştirme önerilerini A'dan Z'ye analiz eder.

---

## 1. Yönetici Özeti ve Mevcut Olgunluk Karnesi

CattleVision bugün **tek başına kurulan, Windows GPU'da gerçek zamanlı çalışan, bağımsız testlerde yüksek doğruluk kanıtlamış, mimarisi otomatik testlerle kilitli** bir sığır duruş analizi platformudur.

### Proje Büyüklüğü ve Envanter
| Bileşen | Kapsam | Boyut / Ölçüm |
|---|---|---|
| **Çekirdek Uygulama (`src/cattle_vision/`)** | 5 katmanlı mimari (`domain`, `core`, `application`, `infrastructure`, `ui`) + `cli` + `sdk` | `49` dosya · `8.431` LOC |
| **Eğitim & Benchmark Hattı (`training/`)** | Veri hazırlama, 3-sınıf dedektör, 2 profil sınıflandırıcı, kalibrasyon, benchmark | `6` betik · `1.874` LOC |
| **Veri & Araç Betikleri (`scripts/`)** | COCO veri çekici, test medyası toplayıcı, uygulama ikonu üretici | `3` betik · `792` LOC |
| **Otomatik Testler (`tests/`)** | 5 AST mimari kuralı + birim/takipçi + uçtan uca ONNX GPU + Qt arayüz | `3` paket · `21/21` test yeşil |
| **Üretim ONNX Modelleri (`models/`)** | YOLO11s (`37,0 MB`) + ConvNeXt-Tiny (`108,8 MB`) + EfficientNet-B0 (`15,6 MB`) | Toplam `161,4 MB` (PyTorch gerektirmez) |
| **Windows Paketleme** | [build_windows.ps1](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/build_windows.ps1) + Inno Setup [CattleVision.iss](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/installer/CattleVision.iss) | Tek kurulumlu Windows masaüstü paketi |

### Eksen Bazlı Olgunluk Değerlendirmesi
| Değerlendirme Ekseni | Olgunluk | Durum Özeti |
|---|---|---|
| **1. Gündüz / Ahır & Mera Duruş AI Motoru** | `9 / 10` | HAMK Otomatik `%99,0`, 97 Foto `%98,9`, 0 insan FP, `13,3–21,3 FPS` GPU. |
| **2. Çoklu Nesne Takibi & Zamansal Kararlılık** | `8,5 / 10` | 2-aşamalı ByteTrack + onay kapısı + `768/1280-D` görsel Re-ID + EMA. |
| **3. Mimari Temizlik & Genişletilebilirlik** | `9,5 / 10` | 9 Core Protocol, tek Composition Root, 5 AST sınır testi, 0 UI/Altyapı sızıntısı. |
| **4. Masaüstü İstemci (UI / UX)** | `8,5 / 10` | 4 modern ekran, Watch Zone, 0-ms eşik, CropInspector, aktif öğrenme, önbellekli geçiş. |
| **5. Gece / IR ve Geniş Açı Küçük İnek Dayanıklılığı** | `5 / 10` | Henüz IR/gece veri seti ve dilimli (SAHI) küçük nesne tespiti eklenmedi. |
| **6. 2. Kilometre Taşı — Davranış & Sağlık Analitiği** | `3 / 10` | `BehaviorAnalyzer` arayüzü ve `CattleBehaviours6` (1.762 klip) hazır; model eğitimi sırada. |
| **7. Kurumsal / Sürü Yönetimi & Kalıcı Hafıza** | `4 / 10` | Python SDK ve JSON/CSV hazır; SQLite geçmiş DB, uyarı motoru ve REST API sırada. |

---

## 2. A'dan Z'ye Mevcut İşlev Envanteri (Bugün Neler Yapıyor?)

### A. Masaüstü Uygulaması (PySide6 / Qt 6 — 4 Ana Ekran)
1. **Analiz Stüdyosu ([studio_view.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/ui/views/studio_view.py)):**
   - Sürükle-bırak, dosya seçici, **Son Açılanlar (Recent Files)** ve kategorize **Hazır Test Örnekleri** menüsü.
   - **Klasör İçi Önceki / Sonraki Gezinti** (`PgUp` / `PgDn`) — ahır klasörlerini tek tek diyalog açmadan inceleme.
   - **İzleme Alanı (`Watch Zone`)**: Görüntü/video üzerinde belirlenen ahır/mera dikdörtgeni dışındaki nesneleri yoksayma.
   - **Manuel Bölge (ROI)**: Gerekirse yalnızca çizilen tek kutuyu doğrudan sınıflandırma.
   - **0-ms Anlık Güven Eşiği Güncelleme**: Sadece `Güven` (`review_threshold`) değiştiğinde modeli yeniden çalıştırmadan raporu, grafiği ve tuvali anında yenileme.
   - **Öncesi / Sonrası Karşılaştırma (`Orijinal - B`)** ve **Duruş Filtre Hapları** (`Tümü / Ayakta / Yatıyor / Belirsiz`).
   - **Etkileşimli Tuval (`MediaCanvas`)**: Tekerlek/buton yakınlaştırma, sürükleyerek kaydırma, kutuya tıklayarak odaklanma, sağ tıkla etiket düzeltme.
   - **Seçili Sığır Yakın Plan Denetçisi (`CropInspector`)**: Seçili ineğin yakın kırpımı, `Yatıyor / Ayakta` olasılık çubukları ve tek tıkla geri bildirim düğmeleri (`Yatıyor`, `Ayakta`, `Sığır Değil`).
   - **Video Oynatıcı & Etkileşimli Zaman Çizelgesi (`TimelineChart`)**: `0.25x–2x` hız, kare-kare adım (`←/→`), fare üzerinde anlık sürü özeti (hover tooltip) ve tıklayarak zamana atlama.
   - **Anlık Sığırlar & Takip Özeti Tabloları**: Takip özetinde bir `#ID`'ye tıklandığında o ineğin göründüğü ilk video karesine otomatik atlama.
   - **Dışa Aktarım**: İşaretli PNG / MP4 medya kaydı ve yalın `JSON` / `CSV` rapor üretimi.

2. **Toplu Analiz ([batch_view.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/ui/views/batch_view.py)):**
   - Klasör veya çoklu dosya seçimi, ilerleme takibi ve güvenli iptal.
   - Dosya başına tespit, ayakta/yatıyor oranı, benzersiz iz sayısı özeti.
   - **Önbellekli Stüdyo Açılışı (`open_cached_report`)**: Tabloda bir satıra çift tıklandığında modeli tekrar çalıştırmadan hazır raporu Stüdyo'da anında açma.
   - Tüm klasör için tek tıkla toplu özet `CSV` dışa aktarımı.

3. **Canlı Kamera İzleme ([live_view.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/ui/views/live_view.py)):**
   - **3 Kaynak Modu**: Ahır Videosu Simülasyonu (döngülü), Yerel Webcam (`0/1`), RTSP / IP Ahır Kamerası.
   - **Sıfır Gecikmeli `LatestFrameStream`**: Yavaşlama/birikme olmadan daima en taze kareyi işleme.
   - **Otomatik Yeniden Bağlanma (RTSP Auto-Reconnect)**: Ağ kopmasında üstel beklemeyle akışı kendiliğinden kurtarma.
   - Canlı `TimelineChart` (son 80 kare), canlı sürü dinlenme/aktiflik yüzdesi, tıklanabilir `CropInspector`, canlı etiket düzeltme ve anlık PNG kare yakalama.

4. **Ayarlar, Modeller ve Aktif Öğrenme ([settings_view.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/ui/views/settings_view.py)):**
   - **Canlı Profil & Donanım Değişimi**: Yeniden başlatmadan `Hassas (ConvNeXt-Tiny)` ↔ `Hızlı (EfficientNet-B0)` ve `auto / dml / cuda / cpu` seçimi.
   - İnce ayar kontrolleri: Tespit güveni, Karıştırıcı marjı, Çift kutu IoS eşiği, `not_cow` veto eşiği, Belirsiz eşiği, Video örnekleme FPS, EMA `α`, Takip onay karesi (`min_hits`), ByteTrack ve Re-ID aç/kapa.
   - **Aktif Öğrenme Depo Yönetimi**: Biriken düzeltme sayacı, klasörü doğrudan açma ve son hatalı kaydı geri alma (`Son Kaydı Geri Al`).
   - **Sistem Sağlamlığı**: Açılışta sessiz GPU `WarmUpWorker`, dönen log dosyaları (`%APPDATA%/CattleVision/logs`), global çökme koruyucu ve modern `ToastBanner` bildirimleri.

### B. Komut Satırı (CLI) ve Harici Python SDK
- **CLI ([cli.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/cli.py)):** `cattle-vision-cli image|video|batch` komutları, `--profile`, `--device`, `--conf`, `--review`, `--sample-fps`, `-o`, `-r`, `--csv`.
- **Python SDK ([sdk.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/sdk.py)):** Harici bir uygulama veya servisin 4 satırda motoru kullanabilmesi:
  ```python
  from cattle_vision import CattleVisionEngine
  engine = CattleVisionEngine(profile="fast", provider="auto")
  engine.warm_up()
  report = engine.analyze_video("ahir.mp4", sample_fps=5.0)
  engine.export_report(report, "rapor.json", format_name="json")
  ```

### C. Doğrulanmış v2.3.0 Bağımsız Benchmark Sonuçları
| Test Seti (Eğitimde Görülmemiş) | Kapsam | Hassas Profil (`ConvNeXt-Tiny`) | Hızlı Profil (`EfficientNet-B0`) |
|---|---|---|---|
| **15-İnek Yoğun Ahır GPU Hızı (DirectML)** | Uçtan uca medyan | `75,4 ms` (**`13,3 FPS`**) | `46,8 ms` (**`21,3 FPS`**) |
| **HAMK Ahır Testi (GT Kutular)** | 1.402 sığır | `%95,9` Doğruluk · `%95,9` F1 | `%93,6` Doğruluk · `%93,5` F1 |
| **HAMK Ahır Testi (Tam Otomatik)** | 1.218 / 1.402 (`%86,9` recall) | **`%99,0` Doğruluk** · `%99,0` F1 | — |
| **97 Yeni Wikimedia Fotoğrafı (GT Kutu)** | 97 farklı mera/ahır | **`%99,0` Doğruluk** (`96/97`) | `%90,7` Doğruluk |
| **97 Yeni Wikimedia Fotoğrafı (Tam Otomatik)** | 89 / 97 tespit (`%91,8`) | **`%98,9` Doğruluk** (Ayakta `%100`) | — |
| **24 Yeni Video Klibi (Tam Otomatik)** | 24 farklı video | `%91,7` (`22/24`, Yatıyor `%100`) | **`%100,0` (`24/24`)** |
| **Gerçek Negatif (At / Koyun / Boş Ahır)** | 12 gerçek görsel | `11/12` sıfır FP (At & boş ahır `%100` temiz) | `11/12` sıfır FP |
| **İnsan + İnekli Video (`internet_video_04`)** | Gerçek zorlu video | `0` insan FP · Zirve `4 → 1` · İz `26 → 5` | `0` insan FP |
| **45 Test Fotosu İç İçe Çift Kutu (`IoS>=0.80`)** | Çift kutu analizi | `21 → 0` (tamamen elendi) | `21 → 0` |

---

## 3. Dürüst Zayıf Nokta ve Sınır Analizi (Gelişim Fırsatları)

Bir ürünü büyütmenin en sağlıklı yolu bugünkü sınırlarını net görmektir:

1. **Geniş Açı / Uzak Küçük İnekler (`HAMK recall %86,9`):** `640×640` tek geçişli YOLO girişi, yüksek tavanlı panoramik ahırlarda arka sıradaki küçük veya ağır örtüşen ineklerin ~%13'ünü kaçırabilmektedir.
2. **Gece / Kızılötesi (IR) ve Düşük Işık Ortamları:** Mevcut eğitim verisi gündüz ve yapay aydınlatmalı ahırlardan oluşur; gece siyah-beyaz IR kamera akışlarında kontrast ve doku dağılımı farklılaştığı için özel gece adaptasyonu gerekir.
3. **Sıkışık Koyun Sürüsü Sınır Durumu:** Gerçek negatif testteki 12 görselden 11'i kusursuz temizdir; ancak çok sıkışık uzak bir koyun sürüsünde (`negatif_02_koyun.jpg`) 8 yanlış tespit kalmıştır.
4. **Hassas Profilin 24-Klip Doğrulama Seçimi:** Eğitim sırasında `photo_val` kümesi küçük (20 örnek) olduğu için 1 örneklik oynama `ConvNeXt-Tiny` en iyi checkpoint seçimini hafif etkilemiş, 24 klipte `EfficientNet-B0` `%100` alırken `ConvNeXt-Tiny` `%91,7` almıştır.
5. **Çok Uzun Videolar (30–60 dk) ve Tek Kamera Limiti:** Uzun ahır kayıtlarında her örneklenen kareyi JPEG byte listesinde RAM'de tutmak yerine LRU disk/bellek önbelleği gerekir; Canlı İzleme şu an tek akış destekler.
6. **Zaman İçi Hafıza, Sağlık Kuralları ve Hayvan Kimliği Eksikliği:** Şu an her analiz bağımsız bir oturumdur; günlük/haftalık sürü dinlenme trendleri, anomali bildirimleri (ısı stresi, uzun süre kalkmama) ve kulak küpesi/RFID kimlik eşleştirmesi henüz yoktur.

---

## 4. Ne Ekleyebiliriz? 3 Ana Kulvarda Ek Geliştirme Önerileri

### Kulvar A — Yapay Zeka ve Görüntü İşleme Geliştirmeleri

| Kod | Öneri | Ne Kazandırır? | Teknik Yaklaşım |
|---|---|---|---|
| **AI-01** | **Gece / Kızılötesi (IR) Modu ve Düşük Işık Eğitimi** | 7/24 kesintisiz ahır izleme (süt inekleri geceleri daha fazla yatar). | Gerçek gece ahır klipleri + IR gri-tonlama, düşük gama, sensör gürültüsü (ISO grain) ve parlak spot ışığı veri artırımı. |
| **AI-02** | **Opsiyonel SAHI / Dilimli (Tiled) Küçük İnek Tespiti** | Geniş açılı 1080p/4K ahır kameralarında tespit duyarlılığını `%86,9 → %94+` bandına çeker. | Yüksek çözünürlüklü kareyi örtüşmeli 2×2 dilime bölüp tek toplu (batch) YOLO geçişi + WBF/IoS birleştirme. |
| **AI-03** | **2. Kilometre Taşı: Davranış Analizi (`BehaviorAnalyzer`)** | Yalnızca duruş değil; **Yem Yeme, Su İçme, Geviş Getirme, Temizlenme, Yürüme** analizi. | Diskte zaten bulunan **1.762 kliplik `CattleBehaviours6`** verisiyle kısa zaman penceresi (8–16 kare) davranış sınıflandırıcısı eğitip mevcut `BehaviorAnalyzer` portuna takmak. |
| **AI-04** | **Anahtar Nokta (Pose Keypoints) & Topallık / Refah Skoru** | Çiftlikler için en yüksek ticari değer: yürürken sırt kavisinden erken topallık (lameness) uyarısı. | Sığır sırt/baş/ayak anahtar noktalarını çıkaran hafif Pose modeli + hareket analizi. |
| **AI-05** | **Hard-Negative Koyun Takviyesi & Kalibrasyon/Val Stabilizasyonu** | `12/12` kusursuz gerçek negatif testi ve Hassas profilde 24 klipte `%100`. | `val` fotoğraf havuzunu genişletmek, kalabalık koyun/keçi kırpımlarını `other_animal` + `not_cow` hard-negative havuzuna eklemek. |
| **AI-06** | **INT8 Kuantize ONNX Profili (Uç Cihaz / Mini-PC)** | GPU'suz ekonomik çiftlik bilgisayarlarında ve Jetson/ARM uç cihazlarda `2–3×` ek CPU hızı. | `onnxruntime.quantization` ile statik/dinamik INT8 kalibrasyon + doğruluk doğrulama. |

---

### Kulvar B — Masaüstü İstemci (UI / UX) Geliştirmeleri

| Kod | Öneri | Kullanıcıya Faydası |
|---|---|---|
| **UX-01** | **Çokgen (Polygon) İzleme Alanı + Kamera Profilleri** | Dikdörtgen yerine perspektif ahır padoklarına birebir oturan çokgen (polygon) çizimi ve kamera başına otomatik kaydetme. |
| **UX-02** | **Çoklu Kamera Duvarı (2×2 / 3×3 RTSP NVR Görünümü)** | Tek ekranda 4 ila 9 ahır kamerasını sırayla (round-robin) analiz edip sürü toplam özetini canlı gösterme. |
| **UX-03** | **Uygulama İçi Geri Bildirim Galerisi & "Modeli İyileştir" Sihirbazı** | Kullanıcının kaydettiği düzeltmeleri görsel galeriyle denetlemesi, yanlışları silmesi ve tek tıkla yerel fine-tune başlatması. |
| **UX-04** | **Uzun Video LRU Kare Önbelleği & Duruş Geçiş İşaretçileri** | 1 saatlik kayıtlarda sabit düşük RAM kullanımı ve zaman çizelgesinde "inek kalktı / yattı" anlarına tek tıkla atlama. |
| **UX-05** | **Klavye Kısayolları Rehberi (`?`) & Oturum Karşılaştırma** | Operatörün uygulamayı çok hızlı öğrenmesi ve iki farklı tarih/ahır raporunu yan yana kıyaslayabilmesi. |

---

### Kulvar C — Ürünleştirme, Karar Destek ve Sürü Yönetimi Entegrasyonu

| Kod | Öneri | Ticari / Ürün Değeri |
|---|---|---|
| **PR-01** | **Yerel SQLite Analiz Geçmişi & Refah Trend Panosu** | "Bu padokta son 7 günde ortalama yatma oranı `%62`'den `%44`'e düştü" gibi erken hastalık/ısı stresi tespiti (süt ineklerinde ideal yatma süresi günde `10–14` saattir). |
| **PR-02** | **Kural Tabanlı Uyarı Motoru (Telegram / E-posta / Webhook)** | Belirlenen eşikler aşıldığında (ör. aşırı ayakta kalma veya uzun hareketsizlik) çiftlik yöneticisine anlık fotoğraflı bildirim. |
| **PR-03** | **FastAPI REST + WebSocket Analiz Sunucusu** | Mevcut `CattleVisionEngine` SDK'sını tek ince katmanla web/mobil Sürü Yönetim Sistemine bağlama. |
| **PR-04** | **Kulak Küpesi (OCR) veya RFID / Pedometre Eşleştirme** | Geçici ByteTrack `#ID`'lerini gerçek hayvan küpe numarasına bağlayarak bireysel hayvan karnesi üretme. |
| **PR-05** | **İmzalı Kurucu, Otomatik Güncelleme & Çevrimdışı Lisanslama** | Sahada interneti kısıtlı çiftliklerde sorunsuz ticari dağıtım ve uzaktan model paketi (`models/manifest.json`) güncellemesi. |

---

## 5. Önceliklendirme Matrisi ve Önerilen Geliştirme Sırası

```mermaid
flowchart LR
    NOW["v2.3.0 - Mevcut Guclu Temel (Durus + Takip + Temiz Mimari)"] --> S3["v2.4 - Saha Dayanikliligi (Gece/IR + SAHI + Polygon Zone + Koyun/Val Cilasi)"]
    S3 --> S4["v2.5 - Davranis ve Hafiza (BehaviorAnalyzer M2 + SQLite Refah Panosu + Uyari Motoru)"]
    S4 --> S5["v3.0 - Kurumsal Platform (Coklu Kamera 2x2 + FastAPI + Suru Yonetimi + RFID/Kupe)"]
```

### Etki × Efor Öncelik Tablosu (Sıradaki Sprint İçin Seçim Rehberi)

| Öncelik | İş Paketi | Etki | Efor | Önerilen Sürüm |
|---|---|---|---|---|
| **1 (Hızlı Kazanç)** | `AI-05` Val stabilizasyonu + koyun hard-negative + `UX-01` Polygon İzleme Alanı | Yüksek | Düşük | **v2.4** |
| **2 (Saha Kritik)** | `AI-01` Gece / IR düşük ışık adaptasyonu + `AI-02` SAHI geniş açı modu | Çok Yüksek | Orta | **v2.4** |
| **3 (Ürün Farkı)** | `AI-03` **2. Kilometre Taşı Davranış Analizi** (`CattleBehaviours6` 1.762 klip) | Çok Yüksek | Orta-Yüksek | **v2.5** |
| **4 (Karar Destek)** | `PR-01` SQLite Refah Trend Panosu + `PR-02` Telegram/Webhook Uyarı Motoru | Çok Yüksek | Orta | **v2.5** |
| **5 (Ölçeklenme)** | `UX-02` Çoklu Kamera Duvarı (2×2 RTSP) + `PR-03` FastAPI Sürü Yönetimi Köprüsü | Çok Yüksek | Orta-Yüksek | **v3.0** |
| **6 (İleri Ar-Ge)** | `AI-04` Topallık / Pose Keypoints + `PR-04` Kulak Küpesi OCR / RFID | Çok Yüksek | Yüksek | **v3.x** |
