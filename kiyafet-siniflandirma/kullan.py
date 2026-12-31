import torch
from torch import nn
from torchvision import datasets, transforms

test = datasets.FashionMNIST(r"C:\fromscratch", train=False, download=True, transform=transforms.ToTensor())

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
model.load_state_dict(torch.load(r"C:\fromscratch\model.pt"))
model.eval()

resim, etiket = test[0]
with torch.no_grad():
    puan = model(resim.unsqueeze(0))
olasilik = puan.softmax(dim=1)

print("Gercek:", test.classes[etiket])
print("Model: ", test.classes[puan.argmax()])
print("Guven: ", olasilik.max().item())

bulunan = 0
for i in range(len(test)):
    resim, etiket = test[i]
    with torch.no_grad():
        olasilik = model(resim.unsqueeze(0)).softmax(dim=1)
    tahmin = olasilik.argmax().item()
    if tahmin != etiket:
        print(i, "gercek:", test.classes[etiket], "| model:", test.classes[tahmin],
              "| guven:", round(olasilik.max().item(), 2))
        bulunan += 1
    if bulunan == 10:
        break
    
guvenler, dogrular = [], []
for i in range(len(test)):
    resim, etiket = test[i]
    with torch.no_grad():
        o = model(resim.unsqueeze(0)).softmax(dim=1)
    guvenler.append(o.max().item())
    dogrular.append(o.argmax().item() == etiket)

g, d = torch.tensor(guvenler), torch.tensor(dogrular)
for esik in (0.0, 0.5, 0.7, 0.9, 0.99):
    gecen = g >= esik
    print(esik, "| otomatik:", round(gecen.float().mean().item(), 3),
          "| dogruluk:", round(d[gecen].float().mean().item(), 3))