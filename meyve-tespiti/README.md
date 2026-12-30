# Edge AI için meyve tespiti

Küçük bir nesne tespit modelini (SSDLite320-MobileNetV3) 5 meyve sınıfıyla
eğitme, eğitim ayarlarını optimizasyon algoritmalarıyla arama ve modeli
INT8'e indirme çalışması.

Sınıflar: Apple, Pear, Orange, Banana, Lemon

## Son model (test seti, 300 görüntü)

| Model | mAP50-95 | mAP50 | Boyut |
|---|---|---|---|
| Referans | 0.247 | 0.370 | 9.4 MB |
| Son model, FP32 | 0.302 | 0.448 | 9.07 MB |
| Son model, INT8 | 0.306 | 0.454 | 2.95 MB |

## Ayar arama (doğrulama seti, tek tohum)

| Yöntem | mAP50-95 | mAP50 |
|---|---|---|
| Referans (30 epoch) | 0.264 | 0.400 |
| Varsayılan ayar, 10 epoch | 0.270 | 0.404 |
| Random search en iyisi (20 deneme) | 0.275 | 0.413 |
| PSO en iyisi (20 deneme) | 0.287 | 0.432 |
| Rastgele kırpma (30 epoch) | 0.291 | 0.437 |

PSO'nun arama alanında kırpma da vardı, random search'te yoktu.
Bu yüzden iki yöntem doğrudan karşılaştırılamaz.

## Tohum testi (3 tohum ortalaması ± std)

| Yöntem | Doğrulama | Test |
|---|---|---|
| Kırpmasız (10 epoch) | 0.266 ± 0.004 | 0.283 ± 0.010 |
| Kırpmalı (30 epoch) | 0.278 ± 0.003 | 0.271 ± 0.009 |

Kırpma doğrulamada önde, testte geride. Etkisi bu veriyle gösterilemedi.

## INT8 dönüşümü (doğrulama seti)

| Yöntem | mAP50-95 | Boyut | Süre (PC, CPU) |
|---|---|---|---|
| FP32 | 0.292 | 9.07 MB | 6 ms |
| INT8, minmax, 200 görüntü | 0.267 | 2.95 MB | 8 ms |
| INT8, yüzdelik 99.995 | 0.285 | 2.95 MB | 8 ms |
| 16 bit aktivasyon, 8 bit ağırlık | 0.294 | 2.95 MB | 21 ms |

Kaybın kaynağı aktivasyonlardaki aşırı değerlerdi. Yüzdelik kalibrasyon
bunları keserek kaybı 0.025'ten 0.006'ya indirdi.

## Öğrenilenler

- 30 epoch'ta eğitim mAP'i yükselirken doğrulama mAP'i düştü (ezberleme).
- Tek tohumla bulunan küçük farklar güvenilir değil.
- Doğrulamada görülen kazanç test setinde kaybolabilir.

## Zayıf yanlar

- Orange sınıfı en çok örneğe sahip olduğu halde en düşük sonucu verdi.
- Test seti küçük (300 görüntü, 48 armut kutusu).
- Hız yalnızca PC'de ölçüldü, hedef cihazda denenmedi.

## Dosyalar

- `indir.py`, `bol.py`: veriyi indirir ve böler
- `egit.py`: modeli eğitir ve ölçer
- `rastgele.py`, `pso.py`: eğitim ayarlarını arar
- `tohum.py`: farklı tohumlarla karşılaştırır
- `int8.py`, `int8_dene.py`, `int8_son.py`: ONNX ve INT8 dönüşümü
- `sinav.py`: test setinde son ölçüm
- `sonuc/`: tüm denemelerin kayıtları

## Çalıştırma

    pip install -r requirements.txt

Betikler yukarıdaki sırayla çalıştırılır. Dosya yolları `C:\meyve` klasörüne
göre yazıldı, gerekirse kodun başından değiştirin.

## Kaynaklar

- Veri: Open Images V7 (Google). Görüntüler CC BY 2.0, etiketler CC BY 4.0.
- Model: torchvision SSDLite320-MobileNetV3 (BSD-3-Clause)
- Kodların yazımında yapay zekadan (Claude) yardım alındı.
