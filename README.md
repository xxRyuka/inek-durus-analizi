# İnek Duruş Analizi

Bu çevrimdışı masaüstü uygulaması, bir fotoğraftaki veya kayıtlı videodaki ineği **Yatıyor** ya da **Ayakta** olarak sınıflandırır. OpenCV ile HOG özellikleri çıkarır ve doğrusal SVM kullanır. Sürükleyerek analiz bölgesi seçilebilir. Çıktı olarak etiketli PNG veya MP4 ve duruş başına kare sayısı alınabilir.

## Uygulamayı çalıştır

Windows için hazırlanan `InekDurusAnalizi.exe` doğrudan açılır. Kaynak kodu çalıştırmak için proje klasöründe [uv](https://docs.astral.sh/uv/) ile şu komutları kullanın.

```powershell
uv sync
uv run python uygulama.py
```

1. **Dosya seç** ile kendi medyanızı açın veya hazır örneklerden birini seçin.
2. Önizlemede, ineğin gövdesini ve ayaklarını kapsayan alanı sürükleyin. Videoda ayağa kalktığında veya yattığında kullanacağı alanı da seçime dahil edin.
3. **Analiz et ve kaydet** ile PNG veya MP4 seçin. Tamamlandığında **Çıktıyı aç** ile sonucu görüntüleyin.

Videoda sabit kamera ve seçilen alan içinde kalan bir inek hedeflenir. Kısa duruş geçişlerinde ve ineğin örtüldüğü karelerde tek başına etiket yanıltıcı olabilir. Çıktı kaynak kare hızını kullanır ve sessizdir.

## Sunum demosu

Uygulamadaki iki örnekle sırasıyla **Yatıyor** ve **Ayakta** tahminini gösterin. [20 saniyelik hazır demo](outputs/demo.mp4) iki gerçek klipteki etiketleri gösterir. Sonuçları anlatırken tek kaynak ahır testini, başka ahırdan kısa klipleri ve bağımsız internet fotoğraflarını ayrı ölçümler olarak kullanın.

## Windows paketi ve komut satırı

Windows PowerShell'de `./build_windows.ps1`, model ile iki örneği içeren `dist/InekDurusAnalizi.exe` dosyasını oluşturur. Komut satırında video çalıştırmak için aşağıdaki örneği kullanın.

```powershell
uv run python inek_durus.py video --girdi kayit.mp4 --cikti outputs/kayit_sonuc.mp4 --bolge-sec
```

Açılan pencerede dikdörtgeni çizin ve **Enter** tuşuna basın. `--roi 120 80 320 240` biçiminde piksel koordinatı da verilebilir. İneğe önceden kırpılmış videolarda bölge seçimi atlanabilir.

## Modeli yeniden eğitme

[HAMK veri arşivini](https://zenodo.org/records/20426189) `data/CowAnalysis_Dataset.zip` konumuna koyun. ZIP dosyasını açmanıza gerek yoktur.

```powershell
uv run python inek_durus.py egit
```

Eğitim `outputs/model.xml` ve `outputs/sonuclar.json` dosyalarını oluşturur. Veri arşivindeki hazır kutular inek görüntülerini kırpmak için kullanılır. Görüntüler griye çevrilir, en-boy oranı korunarak 64×64 boyutuna getirilir ve HOG betimleyicisi çıkarılır. OpenCV'nin doğrusal SVM'i bu betimleyicilerden iki duruşu öğrenir. Eğitim sırasında yatay yansıma ve biraz genişletilmiş kutular da kullanılır. Video tahmininde varsayılan olarak beş karelik çoğunluk filtresi uygulanır. `--pencere 1` doğrudan kare tahminini gösterir.

## Değerlendirme

### Kaynak ahır ve ayrı video klipleri

Arşivde aynı kaydın kareleri iki klasöre dağıldığı için kayıt önekleriyle yeni bir ayrım yapıldı. Eğitim, doğrulama ve test kümeleri sırasıyla 515, 112 ve 142 görüntü içerir. SVM'in `C` değeri doğrulama kümesindeki macro F1'e göre seçildi. 6.500 yinelemeli iki ek eğitim denemesi doğrulamada %84,0 ve %83,1 macro F1 verdi. Bu nedenle %85,6 doğrulama macro F1 sağlayan model korundu.

Test kümesindeki 1.402 inek kutusunda doğruluk **%81,0**, macro F1 **%80,5** çıktı. Doğrulama kümesinde seçilen `C` değeri `0.05`.

| Duruş | Kesinlik | Duyarlılık | F1 | Test örneği |
| --- | ---: | ---: | ---: | ---: |
| Yatıyor | %78,5 | %89,3 | %83,6 | 760 |
| Ayakta | %84,9 | %71,0 | %77,4 | 642 |

Başka bir ahırdan gelen 18 kırpılmış klipte, kare tahminlerinin çoğunluğu **15 klipte** kaynak etiketiyle eşleşti. Yatıyor için 3/6, ayakta için 12/12 klip doğru çıktı. Demo, her iki duruş için doğru işlenen birer klibi gösterir. [Kutu düzeyindeki sonuçlar](outputs/sonuclar.json) · [Klip düzeyindeki sonuçlar](outputs/video_testi.json)

### Bağımsız internet fotoğrafları

Wikimedia Commons'tan 126 aday görsel indirildi. Pozu belirsiz, çok küçük, tekrar eden veya kadrajda tek bir hedef seçilemeyen örnekler elendi. Kalan **78 fotoğrafın** her biri için bir inek elle seçildi. İlk tahminden önce **42 Yatıyor** ve **36 Ayakta** etiketi ve hedef kutusu kaydedildi. Fotoğrafların tamamı eğitim kümesinin dışındadır. [Görsel kaynakları, lisansları ve etiketleri](evaluation/commons.json)

| Aynı 78 fotoğraf üzerinde | Doğru | Doğruluk | Macro F1 |
| --- | ---: | ---: | ---: |
| Elle seçilen inek bölgesi | 59 | %75,6 | %75,1 |
| Her yönde %15 genişletilmiş bölge | 59 | %75,6 | %74,7 |
| Tam fotoğraf | 56 | %71,8 | %68,8 |

Seçilen bölgede 42 yatışın 35'i ve 36 ayakta örneğinin 24'ü doğru bulundu. En sık hata, ayaktaki bir ineğin yatıyor olarak etiketlenmesiydi. Fotoğraf kümesinin tek bir görsel incelemeyle etiketlenmesi ve zor vakaların bir bölümünün elenmesi, sonuçların tüm saha görüntülerine genellenmesini sınırlar. [Fotoğraf bazında tahminler](evaluation/commons_results.json)

![Bağımsız fotoğraf testinde bölgeye göre doğruluk ve karışıklık matrisi](evaluation/sunum_sonuclari.png)

```powershell
uv run python degerlendir.py
uv run python -m unittest discover -s tests -v
```

İlk bağımsız değerlendirme manifestteki fotoğrafları internetteki kaynaklarından alır ve `data/commons` altına önbelleğe yazar.

## Veri kaynakları

Nilmini Pusweli, *Dataset for A Computer Vision-based system for dairy cow behaviour monitoring in a barn environment* (2026). 769 görüntü ve 8.722 duruş kutusu. Veri seti [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) lisansıyla dağıtılır. [Zenodo kaydı](https://doi.org/10.5281/zenodo.20426189)

Huimin Liu, *CattleBehaviours6* (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Demo girdileri `lying-ruminating/00107.mp4` ve `standing-ruminating/00242.mp4` kliplerinden alınmıştır. Demo için bu kliplere tahmin etiketleri eklendi ve iki klip bir videoda birleştirildi. [Zenodo kaydı](https://doi.org/10.5281/zenodo.23064957)

Wikimedia Commons görselleri kendi dosya sayfalarında belirtilen lisanslar altında yayımlanmıştır. Yaratıcı, dosya sayfası ve lisans bilgileri [fotoğraf manifestinde](evaluation/commons.json) yer alır.
