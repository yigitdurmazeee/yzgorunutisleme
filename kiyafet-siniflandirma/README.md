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

## Çalıştırma

    pip install torch torchvision
    python egit.py
    python kullan.py

Dosya yolları `C:\fromscratch` klasörüne göre yazıldı, gerekirse değiştirin.

## Kaynaklar

- Veri: Fashion-MNIST (Zalando Research, MIT lisansı)
- Kod, yapay zekanın (Claude) adım adım yönlendirmesiyle öğrenme amacıyla yazıldı.
