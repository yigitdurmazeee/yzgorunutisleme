# Edge AI için meyve tespiti

Küçük bir nesne tespit modelini (SSDLite320-MobileNetV3) 5 meyve sınıfıyla
eğitip eğitim ayarlarını optimizasyon algoritmalarıyla iyileştirme çalışması.

Sınıflar: Apple, Pear, Orange, Banana, Lemon

## Sonuçlar (doğrulama seti)

| Yöntem | mAP50-95 | Not |
|---|---|---|
| Referans (varsayılan ayar) | 0.264 | mAP50: 0.400, model 9.4 MB |
| Random search (20 deneme) | 0.264 | referansı geçemedi |

Random search'te aranan ayarlar: learning rate, weight decay, batch, renk artırma.
20 kısa deneme (10 epoch) yapıldı, en iyi 3 ayar 30 epoch ile yeniden eğitildi.
Tam eğitimde en iyi sonucu yine varsayılan ayar verdi. Rastgele seçilen
ayarların en iyisi 0.255'te kaldı.

## Dosyalar

- `indir.py`: Open Images V7'den görüntüleri indirir
- `bol.py`: eğitim, doğrulama ve test setlerini hazırlar
- `egit.py`: modeli eğitir ve ölçer
- `rastgele.py`: random search ile eğitim ayarlarını arar
- `denemeler.csv`, `random_search.json`: tüm denemelerin sonuçları

## Çalıştırma

    pip install -r requirements.txt
    python indir.py
    python bol.py
    python egit.py
    python rastgele.py

Dosya yolları `C:\meyve` klasörüne göre yazıldı, gerekirse kodun başından değiştirin.

## Zayıf yanlar

- Orange sınıfı en çok örneğe sahip olduğu halde en düşük sonucu verdi (0.161).
- Sonuçlar tek tohumla alındı, farklı tohumlarla tekrarlanmadı.

## Sıradaki adımlar

- Rastgele kırpma ile veri artırma
- PSO ile ayar arama
- INT8 dönüşümü, boyut ve hız ölçümü

## Kaynaklar

- Veri: Open Images V7 (Google). Görüntüler CC BY 2.0, etiketler CC BY 4.0.
- Model: torchvision SSDLite320-MobileNetV3 (BSD-3-Clause)
- Kodların yazımında yapay zekadan (Claude) yardım alındı.