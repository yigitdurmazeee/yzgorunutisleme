# Kıyafet sınıflandırma (FashionMNIST)

PyTorch ile kurulmuş, hazır ağırlık kullanmadan sıfırdan eğitilmiş küçük bir CNN. 28x28 gri resimleri 10 sınıfa ayırır.
Amaç: eğitim döngüsünü, doğrulamayı ve hata analizini öğrenmek.

## Model

2 Conv (16 ve 32 filtre) + MaxPool + Linear, toplam 20.490 parametre.

## Sonuçlar

Eğitim 50.000, doğrulama 10.000, test 10.000 resim. En iyi epoch doğrulamaya göre seçildi.

| Ölçüm | Değer |
|---|---|
| Test doğruluğu | %90.8 |
| En iyi sınıf: Trouser | %98.6 |
| En zayıf sınıf: Shirt | %74.7 |

Toplam 925 hatanın 535'inde Shirt sınıfı var. En çok karışan ikili Shirt ve T-shirt.

## Güven eşiği

Model emin değilse resmi insana bırakır:

| Eşik | Otomatik karar | Doğruluk |
|---|---|---|
| 0.0 | %100 | %90.8 |
| 0.7 | %90 | %94.9 |
| 0.9 | %78 | %97.5 |

Eşikler test setinde incelendi, gerçek kullanımda doğrulama setiyle seçilmelidir.

## C ile çalıştırma

Modelin hesabı (Conv, ReLU, MaxPool, Linear) PyTorch veya başka bir yapay zeka
kütüphanesi kullanılmadan C ile yazıldı. Ağırlıklar `c/cevir.py` ile
`agirlik.h` dosyasına aktarılıyor.

Bir test resminde 10 sınıfın puanı PyTorch ile karşılaştırıldı, en büyük fark
0.00001'in altında.

Conv ve MaxPool aynı döngüde hesaplanıyor. Böylece ilk katmanın 50 KB'lık ara
sonucu yerine 12,5 KB saklanıyor.

    cd c
    gcc -Wall model.c -o model.exe
    .\model.exe

## STM32 üzerinde çalıştırma

Model, hazır yapay zeka kütüphanesi kullanmadan yazdığım C koduyla NUCLEO-G431RB
(Cortex-M4F, 170 MHz, 128 KB Flash, 32 KB RAM) üzerinde çalışıyor.
Resimler bilgisayardan UART ile gönderiliyor, kart sınıf numarasını geri yolluyor.

| Ölçüm | Sonuç |
|---|---|
| Doğruluk (ilk 1000 test resmi) | 0.909 |
| PyTorch ile aynı cevap | 1000 / 1000 |
| Model süresi (-O0) | 724 ms |
| Model süresi (-O2) | 124 ms |
| Resim başına toplam süre (UART dahil) | 195 ms |
| Flash | 91,8 KB / 128 KB (%72) |
| RAM | 23,9 KB / 32 KB (%75) |

**Karşılaştığım hata:** İlk denemede kart 1000 resmin 920'sinde PyTorch ile aynı
cevabı verdi. Nedeni, UART'tan gelen 1 fazla byte'ın resimleri 1 piksel kaydırmasıydı.
100 ms boyunca veri gelmezse yarım kalan resmi silen bir kontrol ekleyince düzeldi.

**Kurulum:** `stm32/STM32EDGEAI.ioc` ile CubeMX projesini oluşturun. `main.c` ve
`model.c` dosyalarını `Core/Src`, `model.h` ve `c/agirlik.h` dosyalarını `Core/Inc`
klasörüne kopyalayın.

**Test:** `stm32/uart_test.py` içindeki `PORT` ve `KLASOR` değerlerini ayarlayıp
çalıştırın.

## Çalıştırma

    pip install torch torchvision
    python egit.py
    python kullan.py

Dosya yolları `C:\fromscratch` klasörüne göre yazıldı, gerekirse değiştirin.

## Kaynaklar

- Veri: Fashion-MNIST (Zalando Research, MIT lisansı)
- Kod, yapay zekanın (Claude) adım adım yönlendirmesiyle öğrenme amacıyla yazıldı.
