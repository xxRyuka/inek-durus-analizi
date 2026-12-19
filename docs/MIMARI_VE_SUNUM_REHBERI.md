# CattleVision — Sadeleştirilmiş Mimari ve Görüntü İşleme Sunum Rehberi

> **Amaç:** Sunumda **"Sistem nasıl çalışıyor?"**, **"Hangi görüntü işleme tekniğini tam olarak nerede ve neden kullandın?"** ve **"Hocanın soracağı teknik sorulara nasıl net cevap verilir?"** sorularına en sade, anlaşılır şekilde yanıt vermek.

---

## 1. Sadeleştirilmiş Sistem Mimarisi (4 Ana Blok)

Proje karmaşık görünse de temel mantığı **4 temiz bloktan** oluşur. Arayüz ile görüntü işleme motoru birbirinden tamamen ayrıdır:

```mermaid
flowchart TB
    UI["1. Masaustu Arayuz - PySide6 Qt 6 (ui/) - Dosya/Kamera sec, sonucu goster, donmadan QThread ile calistir"]
    PIPE["2. Goruntu Isleme Orkestratoru (application/pipeline.py) - Tespit -> Kirpim -> Siniflandirma -> Takip -> EMA sirasini yonetir"]
    CV["3. Yapay Zeka ve Takip Modulleri (infrastructure/inference + tracking) - YOLO11s, ConvNeXt/EffNet, ByteTrack + Re-ID"]
    IO["4. Medya ve Cizim Araclari (infrastructure/media + persistence) - OpenCV okuma, Pillow Turkce cizim, JSON/CSV rapor"]

    UI -->|"Kare / Video gonderir"| PIPE
    PIPE -->|"Model ve Takip cagirir"| CV
    PIPE -->|"Kare okur, kutu cizer, rapor yazar"| IO
    IO -->|"Isaretli goruntu ve sonuc"| UI
```

**Hoca "Neden böyle 4 parçaya böldün?" diye sorarsa (2 cümlelik cevap):**
> *"Görüntü işleme algoritmalarını arayüzden (PySide6) ve dosya okumadan ayırdık. Böylece bugün masaüstünde çalışan aynı yapay zeka motorunu tek satır kod değiştirmeden komut satırından (CLI) veya harici bir Python servisinden (SDK) çalıştırabiliyoruz; ileride model veya kamera değiştiğinde sadece ilgili kutuyu değiştirmek yetiyor."*

---

## 2. Bir Görüntü Karesi Sistemden Nasıl Geçer? (Adım Adım Görüntü İşleme Hattı)

Sunumda en çok anlatacağın diyagram budur. Tek bir fotoğraf veya video karesi **8 net görüntü işleme adımından** geçer:

```mermaid
flowchart LR
    S1["1. Kare Oku (OpenCV BGR)"] --> S2["2. On Isleme: Letterbox 640x640 + BGR->RGB + 0..1"]
    S2 --> S3["3. 1. Asama Tespit: 3-Sinifli YOLO11s (cow / person / other)"]
    S3 --> S4["4. Filtreleme: Marj + NMS (IoU) + Cift Kutu (IoS)"]
    S4 --> S5["5. Kirpim: %8 Marjli ROI + Letterbox 224x224 + ImageNet Norm"]
    S5 --> S6["6. 2. Asama: ConvNeXt / EffNet (Durus + not_cow Veto + Re-ID Vektor)"]
    S6 --> S7["7. Video Takip: ByteTrack + Kosinus Re-ID + EMA + Histerezis"]
    S7 --> S8["8. Cizim: Pillow UTF-8 + Cakismasiz Etiket Yerlesimi"]
```

---

## 3. Hoca "Bunu Nerede Kullandın, Göster!" Derse — Teknik & Dosya Haritası

Her görüntü işleme tekniğinin **ne yaptığı, hangi parametreyle çalıştığı ve kodda tam hangi satırda olduğu**:

| # | Görüntü İşleme / AI Tekniği | Ne İşe Yarar & Parametre | Kodda Tam Yeri |
|---|---|---|---|
| **1** | **Letterbox Padding & İnterpolasyon** | En-boy oranını bozmadan `640×640`'a sığdırır, boşlukları gri `(114,114,114)` doldurur. Küçültmede `INTER_AREA`, büyütmede `INTER_LINEAR` kullanır. | [yolo_detector.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/infrastructure/inference/yolo_detector.py#L38-L63) |
| **2** | **BGR → RGB & Tensör Dönüşümü** | OpenCV'nin `BGR` formatını `RGB`'ye çevirir, `HWC → CHW` transpoze eder ve `[0,1]` aralığına ölçekler. | [yolo_detector.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/infrastructure/inference/yolo_detector.py#L93-L95) |
| **3** | **3 Sınıflı YOLO11s + Karıştırıcı Marjı** | `cow`, `person`, `other_animal` sınıflarını birlikte tahmin eder. İnsan/at/koyun karışmasın diye $P(\text{cow}) - \max P(\text{other}) \ge 0.08$ ve $P(\text{cow}) \ge 0.34$ şartı arar. | [yolo_detector.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/infrastructure/inference/yolo_detector.py#L115-L127) |
| **4** | **Koordinat Geri Dönüşümü** | `640×640` letterbox uzayındaki kutuları `(cx - pad_x) / scale` ile orijinal görüntü piksellerine geri çevirir; `10×10 px` altı gürültüyü atar. | [yolo_detector.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/infrastructure/inference/yolo_detector.py#L135-L143) |
| **5** | **NMS (IoU) — Standart Çakışma Eleme** | Aynı nesne üzerindeki üst üste binen aday kutuları `cv2.dnn.NMSBoxes` (`IoU >= 0.50`) ile eler. | [yolo_detector.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/infrastructure/inference/yolo_detector.py#L151-L157) |
| **6** | **IoS (İç İçe Çift Kutu Bastırma)** | Standart NMS'in yakalayamadığı "büyük inek kutusu içindeki küçük kafa/gövde kutusu"nu $\text{IoS} = \frac{\text{Kesişim}}{\min(A_1, A_2)} \ge 0.80$ kuralıyla siler. | [yolo_detector.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/infrastructure/inference/yolo_detector.py#L180-L199) · [models.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/domain/models.py#L169-L179) |
| **7** | **İzleme Alanı & %8 Marjlı ROI Kırpma** | İsteğe bağlı bölgenin merkez kontrolünü yapar; tespit kutusunu 4 yandan `%8` genişleterek (`crop_margin=0.08`) bacak/zemin bağlamıyla kırpar. | [pipeline.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/application/pipeline.py#L156-L171) |
| **8** | **ImageNet Z-Score Normalizasyonu** | Kırpımları `224×224` kareye (ortalama renk dolgulu) getirir ve `(x - mean) / std` uygular. | [posture_onnx.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/infrastructure/inference/posture_onnx.py#L63-L86) |
| **9** | **Temperature Scaling (Kalibrasyon)** | Aşırı özgüvenli Softmax çıktısını öğrenilmiş sıcaklıkla ($\text{softmax}(\text{logits}/T)$, $T=0.807$ / $0.787$) kalibre eder; `%65` altını `Belirsiz` işaretler. | [posture_onnx.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/infrastructure/inference/posture_onnx.py#L88-L135) |
| **10** | **2. Aşama `not_cow` Veto Kapısı** | 3 sınıflı sınıflandırıcı (`lying`, `standing`, `not_cow`), $P(\text{not\_cow}) \ge 0.50$ derse 1. aşamadan sızan insan/nesneyi kesin reddeder. | [pipeline.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/application/pipeline.py#L186-L196) |
| **11** | **L2-Normalize Görsel Re-ID Vektörü** | Aynı sınıflandırıcı ağı ek model maliyeti olmadan `768-D` (`ConvNeXt`) veya `1280-D` (`EffNet`) özellik vektörü çıkarır ve birim vektöre ($v / \|v\|_2$) çevirir. | [posture_onnx.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/infrastructure/inference/posture_onnx.py#L144-L148) |
| **12** | **ByteTrack 2-Aşamalı Takip + Re-ID** | Önce yüksek (`>=0.42`), sonra düşük güvenli tespitleri eşler. Skor: $0.65 \cdot \text{IoU} + 0.35 \cdot \text{CosSim}$. Kapanma sonrası `CosSim >= 0.84` ile aynı `#ID`'yi kurtarır. | [byte_reid_tracker.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/infrastructure/tracking/byte_reid_tracker.py#L118-L240) |
| **13** | **EMA + Histerezis (Zamansal Kararlılık)** | Videoda tek karelik etiket titremesini $P_t = \alpha P_{\text{yeni}} + (1-\alpha) P_{t-1}$ ($\alpha=0.45$) ve geçiş direnci (histerezis) ile bastırır. | [pipeline.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/application/pipeline.py#L248-L292) |
| **14** | **Pillow RGBA + Çakışmasız Çizim** | Türkçe karakterleri düzgün çizer, yarı saydam kutu basar ve 6 aday konum deneyerek üst üste binmeyen etiket yerleşimi yapar. | [renderer.py](file:///c:/Users/Ryuka/Desktop/goruntu%20i%C5%9Fleme/src/cattle_vision/infrastructure/media/renderer.py#L38-L73) |

---

## 4. Model Nasıl Eğitildi ve Test Edildi? (Tek Şemada Özet)

```mermaid
flowchart LR
    DATA["7 Acik Veri Kaynagi (HAMK, UniqueData, CattleBehaviours6, Wikimedia, COCO Insan/Hayvan, Animals-10, Negatifler)"] --> SPLIT["Kamera / Video Bazli Bolme (Data Leakage Yok)"]
    SPLIT --> TRAIN["GPU Egitimi - PyTorch CUDA 12.8 (YOLO11s + ConvNeXt-Tiny + EfficientNet-B0)"]
    TRAIN --> CAL["Dogrulama Setinde Temperature Scaling Kalibrasyonu + ONNX Export"]
    CAL --> TEST["3 Bagimsiz Test Seti (HAMK 1402 inek: %99.0 · 97 Foto: %98.9 · 24 Video: %91.7-%100)"]
    TEST --> RUN["Masaustunde ONNX Runtime + DirectML GPU (13.3 - 21.3 FPS)"]
```

### Sunumda Söyleyeceğin Temel Sayılar (Doğrulanmış v2.3.0)
- **Dedektör (`YOLO11s` 3 sınıf):** `cow mAP50 = %91,2` · `other_animal = %80,3` · `person = %65,4`
- **Bağımsız Ahır Testi (HAMK, 1.402 inek):** Tam otomatik uçtan uca doğruluk **`%99,0`** (Macro F1 **`%99,0`**)
- **97 Yeni Fotoğraf (eğitimde hiç görülmemiş):** Tam otomatik doğruluk **`%98,9`** (Ayakta recall **`%100`**)
- **24 Yeni Video Klibi:** Hızlı profil (`EfficientNet-B0`) **`%100,0`** (`24/24`), Hassas profil (`ConvNeXt-Tiny`) **`%91,7`** (`22/24`)
- **Hız (15 inekli yoğun ahır, Windows GPU DirectML):** Hassas **`75,4 ms` (`13,3 FPS`)** · Hızlı **`46,8 ms` (`21,3 FPS`)** (CPU'da `1,5 FPS` idi → **`7–14×` hızlanma**)
- **Yanlış Alarm Koruması:** İnsan+inekli gerçek videoda **`0` insan hatası**; 45 fotoğrafta iç içe çift kutular **`21 → 0`**.

---

## 5. Hocanın Soracağı 14 Görüntü İşleme Sorusu ve Kısa, Net Cevapları

### A. Ön İşleme (Preprocessing) Soruları

**1. "Neden Letterbox yaptınız? Görüntüyü direkt `640×640`'a resize etseydiniz ne olurdu?"**
> Direkt resize görüntüyü dikey veya yatay **sündürür (aspect ratio bozulur)**. Bir ineğin ayakta mı yattığı mı en-boy oranından çok etkilenir; yatay bir ineği dikey sündürmek onu ayakta gibi gösterebilir. Letterbox oranı koruyup kenarlara gri dolgu `(114,114,114)` ekler, çıkışta kutuyu ters formülle orijinal piksele çevirir.

**2. "Küçültürken `INTER_AREA`, büyütürken `INTER_LINEAR` seçmenizin özel sebebi ne?"**
> Görüntü küçültülürken lineer örnekleme pikselleri atladığı için kenarlarda **aliasing (tırtıklanma / moiré)** oluşturur; `INTER_AREA` piksel alanı ortalaması aldığı için daha temiz küçültür. Büyütmede ise `INTER_LINEAR` hem pürüzsüz hem hızlıdır.

**3. "OpenCV `BGR` okuyor, bunu nerede `RGB`'ye çevirdiniz ve neden ImageNet mean/std kullandınız?"**
> Hem dedektörde hem sınıflandırıcıda `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)` ile `RGB`'ye çevirdik. Sınıflandırıcılar (`ConvNeXt-Tiny` ve `EfficientNet-B0`) **ImageNet ön-eğitimli (Transfer Learning)** ağırlıklarla başladığı için giriş dağılımının aynı olması gerekir; bu yüzden `(x - mean) / std` z-score normalizasyonu uyguladık.

---

### B. Nesne Tespiti (Detection) Soruları

**4. "Neden tek bir YOLO modeliyle doğrudan `yatan_inek` ve `ayakta_inek` bulmadınız? Neden 2 aşamalı mimari?"**
> Tek aşamalı YOLO aynı özellik haritasında hem nesnenin yerini hem ince bacak/duruş ayrıntısını çözmeye çalışır; özellikle farklı ahır ve kamera açılarında genellemesi zayıflar. İki aşamalı yaklaşımda YOLO sadece **hayvanı bulmaya**, 2. aşama (`ConvNeXt-Tiny`) ise **`224×224` yakın kırpımdan ince duruş + doğrulama** yapmaya odaklanır. Bu sayede farklı kaynaklardaki bağımsız testlerde `%99`'a yakın doğruluk aldık.

**5. "NMS (IoU) zaten var; neden bir de IoS (Intersection over Smaller) eklediniz?"**
> Standart NMS, $\text{IoU} = \frac{\text{Kesişim}}{\text{Birleşim}}$ hesabına bakar. Büyük bir inek kutusunun içinde sadece kafasını veya sırtını alan küçük bir ikinci kutu oluştuğunda IoU yalnızca `~0.25` çıkar, dolayısıyla `0.50` eşikli NMS onu **silemez** ve aynı inek 2 kez sayılır. **IoS** kesişimi *küçük kutunun alanına* böler ($\text{IoS} \approx 1.0$) ve yan yana duran komşu inekleri silmeden sadece iç içe çift kutuları temizler (`21 → 0`).

**6. "Dedektörü neden sadece `cow` (1 sınıf) değil de 3 sınıf (`cow`, `person`, `other_animal`) eğittiniz?"**
> Tek sınıflı dedektörde model ahırdaki çalışanı, atı veya koyunu "arka plandan farklı canlı nesne" olarak görüp düşük güvenle `cow` sanabiliyor. `person` ve `other_animal` sınıflarını açıkça öğrettiğimizde model bunları kendi sınıfına atıyor ve $P(\text{cow}) - \max P(\text{other}) \ge 0.08$ marj filtresiyle 1. aşamada eliyor.

---

### C. Sınıflandırma & Kalibrasyon Soruları

**7. "Tespit kutusunu kırparken neden `%8` marj (genişletme) eklediniz?"**
> Sıkı (tight) tespit kutuları bazen ineğin bacak altlarını veya zemine temas noktasını keser. Duruş ayrımında **"bacaklar zemine dik mi, yoksa gövde zemine oturmuş mu?"** en kritik görsel ipucudur; `%8` marj bu çevre bağlamını korur.

**8. "Softmax zaten 0 ile 1 arası olasılık veriyor; Temperature Scaling (Sıcaklık Kalibrasyonu) neden gerekli?"**
> Derin sinir ağları genellikle **aşırı özgüvenli (overconfident)** olur; yanlış tahminde bile `%98` verebilir. Doğrulama setinde NLL (Negative Log-Likelihood) kaybını minimize eden bir $T$ katsayısı öğrenip $\text{softmax}(z / T)$ uyguladığımızda üretilen yüzdeler gerçek doğruluk oranıyla uyumlu hale gelir. Böylece `%65` altı gerçekten belirsiz olan kareleri güvenle `Belirsiz` sınıfına ayırabiliriz.

**9. "2. aşamadaki `not_cow` veto kapısı ne işe yarıyor?"**
> Çift katmanlı güvenlik sağlar. 1. aşamada YOLO'dan nadir de olsa sızabilecek bir insan, makine veya başka hayvan kırpımı 2. aşamaya geldiğinde `ConvNeXt` / `EfficientNet` yakın plandan bakıp $P(\text{not\_cow}) \ge 0.50$ diyerek tespiti iptal eder (doğrulama `not_cow F1 = %99,6`).

---

### D. Video Takibi & Zamansal İşleme Soruları

**10. "Neden basit IoU takipçisi değil de 2 aşamalı ByteTrack + Re-ID kullandınız?"**
> Ahırda inekler birbirinin arkasından geçerken tespit güveni geçici olarak düşer (`0.30`'a iner). Klasik takipçi eşik altındaki kutuyu attığı için izi koparır. **ByteTrack** önce yüksek güvenli, ardından düşük güvenli kutuları aktif izlerle eşler. İnek tamamen kapanıp birkaç kare sonra geri döndüğünde ise IoU sıfır olsa bile **Görsel Re-ID** (kosinüs benzerliği `>= 0.84`) ile aynı `#ID`'yi geri verir.

**11. "Re-ID için ikinci bir yapay zeka modeli mi çalıştırdınız? Bu sistemi yavaşlatmadı mı?"**
> Hayır, ek model maliyeti **sıfır**. Duruş sınıflandırıcısının zaten hesapladığı son öznitelik haritası (global average pooling çıkışı: `768-D` veya `1280-D` vektör) aynı ONNX geçişinde 2. çıkış olarak alınır, L2-normalize edilir ve kosinüs benzerliği tek bir `np.dot` çarpımıyla hesaplanır.

**12. "EMA ve Histerezis olmasa videoda ne problem yaşanır?"**
> Video kare kare bağımsız sınıflandırılırsa, sınırda duran bir ineğin etiketi hareket bulanıklığı yüzünden saniyede birkaç kez `Ayakta ↔ Yatıyor` diye titrer (flicker) ve yanlış "kalktı/yattı" geçiş sayısı oluşur. **EMA** ($\alpha=0.45$) olasılıkları zaman içinde yumuşatır; **Histerezis** ise durum değiştirmek için daha yüksek bir güven eşiği isteyerek bu titremeyi keser.

---

### E. Değerlendirme, Veri ve Donanım Soruları

**13. "Test sonuçlarınızda Data Leakage (veri sızıntısı) olmadığını nasıl garanti ettiniz?"**
> Aynı videonun ardışık karelerini train ve val'e rastgele dağıtmak yapay yüksek skor üretir. Biz veriyi **kamera/video/kaynak grubu bazında** böldük; ayrıca modeli eğitimde **hiç görmediği 3 tamamen ayrı bağımsız test kümesinde** (HAMK test 1.402 inek, 97 yeni Wikimedia fotoğrafı, 24 yeni video klibi) test ettik.

**14. "Neden masaüstünde PyTorch yerine ONNX Runtime + DirectML kullandınız?"**
> PyTorch + CUDA yaklaşık `3 GB` yer kaplar ve sadece NVIDIA kartlarda çalışır. Eğitimi PyTorch + CUDA 12.8 ile yapıp modelleri **ONNX** formatına dönüştürdük; masaüstünde **ONNX Runtime DirectML** kullanarak hem uygulama boyutunu küçülttük hem de Windows'ta NVIDIA, AMD ve Intel GPU'ların hepsinde ek sürücü kurmadan `13–21 FPS` gerçek zamanlı hız elde ettik.
