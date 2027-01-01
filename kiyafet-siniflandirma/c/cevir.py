import torch
from torch import nn
from torchvision import datasets, transforms

KLASOR = r"C:\fromscratch"

test = datasets.FashionMNIST(KLASOR, train=False, download=True, transform=transforms.ToTensor())

model = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(32 * 7 * 7, 10),
)
model.load_state_dict(torch.load(KLASOR + r"\model.pt"))
model.eval()

def parantez(t, tip):
    if t.dim() == 0:
        return f"{t.item():.8e}f" if tip == "float" else str(int(t))
    return "{" + ", ".join(parantez(alt, tip) for alt in t) + "}"

def yaz(f, tip, ad, t):
    boyut = "".join(f"[{b}]" for b in t.shape)
    f.write(f"static const {tip} {ad}{boyut} = {parantez(t, tip)};\n")

# 1) Ağırlıklar
adlar = {"0.weight": "conv1_w", "0.bias": "conv1_b",
         "3.weight": "conv2_w", "3.bias": "conv2_b",
         "7.weight": "lin_w",   "7.bias": "lin_b"}
toplam = 0
with open(KLASOR + r"\agirlik.h", "w") as f:
    f.write("#pragma once\n#include <stdint.h>\n")
    for eski, t in model.state_dict().items():
        print(eski, "->", adlar[eski], list(t.shape))
        yaz(f, "float", adlar[eski], t)
        toplam += t.numel()
print("Toplam sayi:", toplam)

# 2) Deneme resmi ve PyTorch'un verdiği puanlar
resim, etiket = test[0]
with torch.no_grad():
    puan = model(resim.unsqueeze(0))[0]
with open(KLASOR + r"\ornek.h", "w") as f:
    f.write("#pragma once\n#include <stdint.h>\n")
    yaz(f, "uint8_t", "ornek_resim", (resim * 255).round().flatten())
    yaz(f, "float", "ornek_puan", puan)
print("Etiket:", etiket, test.classes[etiket])
print("Puanlar:", [round(p, 3) for p in puan.tolist()])
