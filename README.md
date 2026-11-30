# İnek Duruş Analizi

Çevrimdışı Windows uygulaması bir fotoğraf veya kayıtlı videoda seçilen ineği **Yatıyor** ya da **Ayakta** olarak sınıflandırır. Modelin kararı sınıra yakınsa sonuç **Kontrol gerekli** olarak görünür.

## Uygulamayı aç

Windows paketi, model ve tüm test örneklerini içerir. `dist/InekDurusAnalizi.exe` dosyasını açabilir veya projeyi [uv](https://docs.astral.sh/uv/) ile kaynak koddan çalıştırabilirsin.

```powershell
uv sync
uv run python uygulama.py
```

- **İnternet testleri** ilk açılan sekmedir. Fotoğraf ve video listesinden bir örnek seçerek **Gerçek duruş**, **Model tahmini** ve sonucun doğru, hatalı ya da kontrole açık olduğunu görebilirsin. **Bu örneği analiz et** düğmesi aynı dosyayla modeli yeniden çalıştırır.
- **Kendi dosyamı analiz et** sekmesinde önce dosyayı aç, ardından ineğin gövdesini ve ayaklarını kapsayan bir kutu çiz. İnek kadrajı dolduruyorsa **Tam kareyi kullan** düğmesine bas. **Analiz et** sonucu ekranda gösterir. İstersen **Sonucu kaydet** ile PNG veya sessiz MP4 çıktısı alabilirsin.

Video, sabit kamerada seçilen bölgede kalan bir ineği hedefler. Birden çok ineğin bulunduğu görüntüde test edilecek hayvanı kutuyla seç.

Windows paketini yeniden oluşturmak için `./build_windows.ps1` çalıştır. Python komut satırıyla video işlemek için şu komutu kullan.

```powershell
uv run python inek_durus.py video --girdi kayit.mp4 --cikti outputs/sonuc.mp4 --bolge-sec
```

## Yeni internet testleri

Wikimedia Commons'tan 193 aday görsel toplandı. Belirgin tekrarlar, sanat eserleri ve duruşu güvenilir biçimde seçilemeyen kareler elendikten sonra **97 fotoğraf** kaldı. Model çalıştırılmadan önce, her fotoğrafta bir ineğin kutusu ve duruşu görsel olarak işaretlendi. Fotoğraflardan 55'i yatıyor, 42'si ayakta. [Fotoğraf kaynakları, lisansları ve etiketleri](evaluation/fresh.json)

**24 test klibi**, CattleBehaviours6 içinden iki temel duruş dengeli olacak şekilde ayrıldı. Klip sonucu, zaman boyunca eşit aralıkla alınan 11 karenin çoğunluğuyla oluşturuldu. Uygulamanın kendi dosya analizi tüm kareleri işler. [Klip kaynakları ve etiketleri](evaluation/clips.json)

| Eğitimden ayrı örnekler | Önceki model | Yeni model, her örneğe karar verildiğinde |
| --- | ---: | ---: |
| Fotoğraf, elle seçilen inek bölgesi | 69/97 (%71,1) | 92/97 (%94,8) |
| Video klibi, 11 kare çoğunluğu | 15/24 (%62,5) | 20/24 (%83,3) |

Uygulamada düşük skorlu tahminler kontrol için işaretlendiğinde fotoğraf sayımı **75 doğru · 3 hatalı · 19 kontrol gerekli**, klip sayımı **19 doğru · 4 hatalı · 1 kontrol gerekli**. Tablo eşit koşullarda yapılan iki sınıflı karşılaştırmayı gösterir. Uygulama ise kontrol durumunu ayrı gösterir. Ölçümler seçilen fotoğrafları ve klipleri temsil eder. [Örnek bazında sonuçlar](evaluation/fresh_results.json)

![Yeni fotoğraf ve video testleri](evaluation/sunum_sonuclari.png)

## Eğitim ve tekrar üretim

Yeni modeller OpenCV DNN ile hazır MobileNetV2 özelliklerini çıkarır ve doğrusal SVM kullanır. Fotoğraf modeli ayrıca HOG kullanır ve HAMK ahır kayıtlarıyla önceki internet fotoğraflarının bir bölümünden öğrenir. Eski fotoğrafların geliştirme ayrımı fotoğrafçıya göre, HAMK ayrımı kaynak kayda göre yapıldı. Video modeli için HAMK desteğiyle 96 eğitim klibi ve 32 doğrulama klibi kullanıldı. Yeni test klipleri bu iki gruptan ayrı tutuldu. [Fotoğraf eğitimi](evaluation/validation_v2.json) · [Video eğitim dosyaları](evaluation/video_training.json) · [Video doğrulaması](evaluation/validation_video.json)

[HAMK arşivini](https://zenodo.org/records/20426189) `data/CowAnalysis_Dataset.zip` konumuna koy. Ardından aşağıdaki komutları kullan. Son iki komut hazır modelle ve depodaki test dosyalarıyla çalışır.

```powershell
uv run python egit_v2.py
uv run python egit_video.py --video-arsivi data/CattleBehaviours6.zip
uv run python yeni_testler.py
uv run python -m unittest discover -s tests -v
```

## Veri kaynakları

- Nilmini Pusweli, HAMK ahır görüntüleri. CC BY 4.0. [Zenodo](https://zenodo.org/records/20426189)
- Huimin Liu, CattleBehaviours6. CC BY 4.0. Test klipleri kaynak MP4 dosyalarıdır. [Zenodo](https://zenodo.org/records/23064957)
- Wikimedia Commons. Test görselleri yeniden boyutlandırılmış JPEG kopyalarıdır. Her görsel için yaratıcı, dosya sayfası ve lisans bilgileri galeride ve manifestte yer alır. [Manifest](evaluation/fresh.json)
- ONNX Model Zoo MobileNetV2. Apache 2.0. Özellik ağına yapılan değişiklikler model notunda yer alır. [Model notu](models/NOTICE.md)
