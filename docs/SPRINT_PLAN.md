# CattleVision — Bağımsız Güçlendirme Sprint Planı (v2.2)

> **Sprint Hedefi:** Sürü Yönetim Sistemi entegrasyonuna geçmeden önce **CattleVision çekirdek görüntü işleme motorunu, performansını, takip kararlılığını, katman izolasyonunu, masaüstü UX deneyimini ve dağıtım altyapısını** kendi başına kusursuz, hızlı ve kurulabilir bir seviyeye taşımak.  
> **Durum:** **TAMAMLANDI (v2.3.0)** — 20/20 otomatik test geçti; v2.2 bağımsız güçlendirme + v2.3 genel 3-sınıflı dedektör/veto/IoS/RTSP/UX sprintleri tamamlandı.

---

## v2.3 Genel Doğruluk, Takip ve İstemci İyileştirmeleri (Tamamlandı)
- [x] **SP-14 · 3-Sınıflı Genel Dedektör (`cow` / `person` / `other_animal`):** 1.935 COCO genel sahnesi (1.150+ insan + sığır+insan ortak sahneleri + diğer hayvanlar + arka plan) ile insan unutma sorunu kökünden çözüldü (`Sığır val mAP50 %91,2`, gerçek negatif `8/12 → 11/12`, `internet_video_04` insan FP `0`).
- [x] **SP-15 · 3-Sınıflı Veto Sınıflandırıcılar (`lying` / `standing` / `not_cow`):** Hem `accurate` (`ConvNeXt-Tiny`, `not_cow` F1 `%99,6`) hem `fast` (`EfficientNet-B0`, `not_cow` F1 `%98,9`) çift çıktılı (logits + Re-ID embedding) olarak yeniden eğitildi.
- [x] **SP-16 · İç İçe Çift Kutu Bastırma (`IoS >= 0.80`) & ByteTrack Onay Kapısı + Histerezis:** 45 test fotoğrafında iç içe çift kutu `21 → 0`; `internet_video_04` hayalet track sayısı `26 → 5`.
- [x] **SP-17 · RTSP Auto-Reconnect Bug Fix, Sıfır-Gecikmeli `LatestFrameStream` & Sessiz GPU Warm-Up:** `CameraStream.reconnect()` dönüş tipi hatası düzeltildi, canlı akışta tampon gecikmesi kaldırıldı, açılışta sessiz GPU ön-ısıtma eklendi.
- [x] **SP-18 · İstemci UX Hızlandırıcıları:** Klasör içi Önceki/Sonraki (`PgUp/PgDn`), İzleme Alanı (`Watch Zone`), Güven eşiğinde `0 ms` yeniden etiketleme, Toplu Analiz → Stüdyo önbellekli açılış, Zaman Çizelgesi hover ipucu, Canlı Kamera Kırpım Denetçisi, Geri Bildirim klasör/geri-al yönetimi ve aktif öğrenme eğitim bağlantısı.

---

## In-Sprint (v2.2 — Tamamlananlar)

### 1. Performans, GPU Hızlandırma ve Çift Model Profili
- [x] **SP-01 · Windows GPU Çıkarım Hızlandırma (`DirectML`):** `onnxruntime-directml` entegre edildi. 15 inekli ahır karesinde gecikme CPU `666,4 ms` (1,5 FPS) → **GPU DirectML `91,3 ms` (10,9 FPS)** (`7,3×` hızlanma); Hızlı profilde **`50,2 ms` (19,9 FPS, `13,3×` hızlanma)**!
- [x] **SP-02 · Çift Model Profili (`accurate` vs `fast`) ve Canlı Reload:**
  - `accurate`: ImageNet-22k **ConvNeXt-Tiny** (`106,2 MB`, çift çıktılı `768-D` embedding) — HAMK Otomatik `%99,4`, 97 Foto `%99,0`, 24 Video `%100,0`.
  - `fast`: v2.1 verisiyle eğitilmiş **EfficientNet-B0** (`15,3 MB`, çift çıktılı `1280-D` embedding) — HAMK GT `%94,6`, 97 Foto `%91,8`, 24 Video `%100,0`, GPU'da **19,9 FPS**.
  - Ayarlar ekranından yeniden başlatmadan anında canlı model/donanım değiştirme (`MediaAnalysisService.reload_models`).
- [x] **SP-03 · Çift Çıktılı (Logits + Embedding) Sınıflandırıcı & ByteTrack + Re-ID Takipçi:** `ByteReIdTracker` (2 aşamalı yüksek/düşük güven + kapanma sonrası kosinüs Re-ID kurtarma) canlı boru hattına bağlandı ve birim testiyle doğrulandı.
- [x] **SP-04 · Dedektör Karıştırıcı (At/Koyun) Marj Kontrolü:** `YoloOnnxDetector` içine `P(cow) - max P(other_animal) >= confuser_margin` filtresi ve Ayarlar ekranı kontrolü eklendi.

### 2. Mimari İzolasyon, Sağlamlık ve Dağıtım Altyapısı
- [x] **SP-05 · %100 UI Katman İzolasyonu:** `ui/` katmanındaki tüm doğrudan `cv2` ve `infrastructure` bağımlılıkları `MediaAnalysisService` cephesine taşındı; `test_ui_layer_never_imports_cv2_or_infrastructure_internals` AST testiyle kalıcı olarak kilitlendi. `MainWindow → SettingsView` için public `sync_config()` eklendi.
- [x] **SP-06 · Temiz Harici Entegrasyon Cephesi (`CattleVisionEngine` SDK):** Sürü Yönetim Sistemi'nin 3 satırda çağırabileceği tipli `cattle_vision.CattleVisionEngine` SDK'sı oluşturuldu ve test edildi.
- [x] **SP-07 · Dönen Loglama, Global Çökme Koruması ve RTSP Auto-Reconnect:** `%APPDATA%/CattleVision/logs/cattle_vision.log` (5 MB × 3 dosya), global `sys.excepthook` hata diyaloğu ve kopan RTSP akışlarında üstel beklemeli (`1s → 2s → 4s → 8s`) otomatik yeniden bağlanma eklendi.
- [x] **SP-08 · Uygulama İkonu, Temiz Paketleme ve Windows Kurucu:** Çoklu çözünürlüklü `assets/cattle_vision.ico` üretildi; `build_windows.ps1` (WebEngine/Pdf/torch hariç tutmalı) ve Türkçe destekli Inno Setup kurucu betiği (`installer/CattleVision.iss`) hazırlandı. *(Not: `PySide6-Essentials` tek başına Windows'ta `PySide6/__init__.py` DLL yükleyicisini içermediği için geliştirme ortamında `PySide6` korundu; gereksiz WebEngine/Pdf modülleri PyInstaller paketleme aşamasında dışlandı.)*

### 3. Masaüstü UX ve Etkileşim Güçlendirmeleri
- [x] **SP-09 · Seçili Sığır Yakın Plan Denetçisi (`CropInspector`):** Seçilen ineğin yakın kırpımı, tespit güveni ve Yatıyor/Ayakta olasılık çubukları sağ panelde anlık görüntülenir.
- [x] **SP-10 · Öncesi / Sonrası Karşılaştırma (`Orijinal (B)`) & Duruş Filtre Çubuğu:** `B` kısayoluyla kutusuz ham görüntü karşılaştırması ve `Tümü / Ayakta / Yatıyor / Belirsiz` anlık filtreleme eklendi.
- [x] **SP-11 · Sağ Tıkla & Kırpım Denetçisinden Etiket Düzeltme (Yerel Geri Bildirim Deposu):** Yanlış/belirsiz inekler tek tıkla `Yatıyor / Ayakta / Sığır Değil` olarak `%APPDATA%/CattleVision/feedback` altına kaydedilir.
- [x] **SP-13 · Son Açılan Dosyalar (Recent Files) & Modern Toast Bildirimleri:** Kalıcı son 10 dosya geçmişi ve sağ altta otomatik kaybolan bildirim şeridi eklendi.
- *Kapsam Dışı Bırakılan:* **SP-12 (Görsel HTML Rapor)** kullanıcı geri bildirimi üzerine gereksiz yük oluşturmamak için çıkarıldı; dışa aktarım yalın **JSON / CSV** olarak korundu.

---

## Backlog (Sonraki Fazlar)

### A. Sürü Yönetim Sistemi Entegrasyonu & 7/24 Çiftlik Operasyonu
- **BL-01 · SQLite / PostgreSQL Analiz Geçmişi ve Trend Dashboard'u**
- **BL-02 · Sağlık / Refah Uyarı Motoru ve Bildirimler (Telegram / E-posta / Webhook)**
- **BL-03 · Ahır Bölge (Zone) Poligon Yönetimi (Yataklık / Yemlik / Koridor)**
- **BL-04 · Çoklu Kamera Duvarı (2×2 / 3×3 RTSP Wall)**

### B. Yapay Zeka & İleri Ürün Özellikleri
- **BL-05 · Gece Görüşü (IR / Düşük Işık) Dayanıklılığı**
- **BL-06 · 2. Kilometre Taşı — Davranış Analizi Eklentisi (`BehaviorAnalyzer`: Yem Yeme, Su İçme, Geviş, Temizlenme)**
- **BL-07 · Biyomekanik Duruş / Topallık Skoru (Keypoint Pose)**
- **BL-08 · Çevrimdışı Lisanslama & Otomatik Güncelleme Kontrolü**
