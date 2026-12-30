# Edge AI için meyve tespiti

Küçük bir nesne tespit modelini (SSDLite320-MobileNetV3) 5 meyve sınıfıyla
eğitip eğitim ayarlarını optimizasyon algoritmalarıyla iyileştirme çalışması.

Sınıflar: Apple, Pear, Orange, Banana, Lemon

## Sonuçlar (doğrulama seti)

| Yöntem | mAP50-95 | mAP50 |
|---|---|---|
| Referans (varsayılan ayar, 30 epoch) | 0.264 | 0.400 |
| Varsayılan ayar, 10 epoch | 0.270 | 0.404 |
| Random search en iyisi (10 epoch) | 0.275 | 0.413 |
| Rastgele kırpma (0.5, 30 epoch) | 0.291 | 0.437 |
| PSO en iyisi (20 deneme, 15 epoch) | 0.287 | 0.432 |
| Yöntem | mAP50-95 ortalama | std |
|---|---|---|
| Kırpmasız (10 epoch) | 0.266 | 0.004 |
| Rastgele kırpma (30 epoch) | 0.278 | 0.003 |

Random search'te aranan ayarlar: learning rate, weight decay, batch, renk artırma.
20 kısa deneme (10 epoch) yapıldı, en iyi 3 ayar 30 epoch ile yeniden eğitildi.
Üçünde de 30 epoch daha düşük sonuç verdi: model uzun eğitimde ezberliyor.
Random search'ün varsayılan ayara üstünlüğü (0.004) tek tohumla kesin değildir.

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

Dosya yolları `sonuc/denemeler.csv, sonuc/random_search.json` klasörüne göre yazıldı, gerekirse kodun başından değiştirin.

## Zayıf yanlar

- Orange sınıfı en çok örneğe sahip olduğu halde en düşük sonucu verdi (0.161).
- Sonuçlar tek tohumla alındı, farklı tohumlarla tekrarlanmadı.

## Sıradaki adımlar



- INT8 dönüşümü, boyut ve hız ölçümü

## Kaynaklar

- Veri: Open Images V7 (Google). Görüntüler CC BY 2.0, etiketler CC BY 4.0.
- Model: torchvision SSDLite320-MobileNetV3 (BSD-3-Clause)
- Kodların yazımında yapay zekadan (Claude) yardım alındı.
