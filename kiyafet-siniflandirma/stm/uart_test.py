import time
import serial
import torch
from torch import nn
from torchvision import datasets

PORT   = "COM9"
ADET   = 1000                 # kaç resim denenecek (en fazla 10000)
KLASOR = r"C:\fromscratch"

test = datasets.FashionMNIST(KLASOR, train=False, download=True)

# Karşılaştırma için bilgisayardaki model
model = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(32 * 7 * 7, 10),
)
model.load_state_dict(torch.load(KLASOR + "/model.pt", map_location="cpu"))
model.eval()

kart = serial.Serial(PORT, 115200, timeout=2)
time.sleep(0.5)
kart.reset_input_buffer()     # eskiden kalan byte varsa sil


def karta_sor(resim):
    kart.write(resim.numpy().tobytes())     # 784 byte gönder
    cevap = kart.read(1)                    # 1 byte cevap bekle
    if len(cevap) == 0:
        raise SystemExit("Cevap gelmedi. RESET'e basıp tekrar dene.")
    return cevap[0]


kart_dogru = pc_dogru = ayni = 0
basla = time.time()

for i in range(ADET):
    resim  = test.data[i]
    etiket = int(test.targets[i])

    kart_cevap = karta_sor(resim)
    with torch.no_grad():
        pc_cevap = int(model(resim.view(1, 1, 28, 28) / 255.0).argmax())

    kart_dogru += kart_cevap == etiket
    pc_dogru   += pc_cevap == etiket
    ayni       += kart_cevap == pc_cevap

    if i == 0:
        print("Ilk resim | gercek:", etiket, "| kart:", kart_cevap, "| PC:", pc_cevap)
    if (i + 1) % 100 == 0:
        print(i + 1, "resim bitti")

sure = time.time() - basla
kart.close()

print("Kart dogruluk:", round(kart_dogru / ADET, 4))
print("PC dogruluk:  ", round(pc_dogru / ADET, 4))
print("Ayni cevap:   ", ayni, "/", ADET)
print("Resim basina: ", round(sure / ADET * 1000), "ms (gonderme dahil)")
