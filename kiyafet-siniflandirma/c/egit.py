import torch #tensor gpu gradyan sgd
from torch import nn #Modelin parçaları: katmanlar ve kayıp fonksiyonu
from torch.utils.data import DataLoader 	#Resimleri karıştırıp batch batch getirir
from torchvision import datasets, transforms #Hazır veri setini indirir, Resmi tensöre çevirir
torch.manual_seed(0)
egitim = datasets.FashionMNIST(r"C:\fromscratch", train=True, download=True, transform=transforms.ToTensor())
test = datasets.FashionMNIST(r"C:\fromscratch", train=False, download=True, transform=transforms.ToTensor())
egitim_p, val = torch.utils.data.random_split(egitim, [50000, 10000])

egitim_dl = DataLoader(egitim_p, batch_size=64, shuffle=True)
val_dl = DataLoader(val, batch_size=64, shuffle=False)
test_dl = DataLoader(test, batch_size=64, shuffle=False)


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

def olc(dl, adet):
    model.eval()
    dogru = 0
    with torch.no_grad():
        for x, y in dl:
            dogru += (model(x).argmax(dim=1) == y).sum().item()
    return dogru / adet
# print ("epoch kayip dogruluk")
kayip_fn = nn.CrossEntropyLoss()
opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
en_iyi = 0
for epoch in range(20):
    model.train()
    toplam = 0
    for x, y in egitim_dl:
        kayip = kayip_fn(model(x), y)
        opt.zero_grad()
        kayip.backward()
        opt.step()
        toplam += kayip.item()

    val_dogruluk = olc(val_dl, len(val))
    print(epoch + 1, toplam / len(egitim_dl), val_dogruluk)

    if val_dogruluk > en_iyi:
        en_iyi = val_dogruluk
        torch.save(model.state_dict(), r"C:\fromscratch\model.pt")

model.load_state_dict(torch.load(r"C:\fromscratch\model.pt"))
print("Test:", olc(test_dl, len(test)))

tablo = torch.zeros(10, 10, dtype=torch.int)
with torch.no_grad():
    for x, y in test_dl:
        tahmin = model(x).argmax(dim=1)
        for g, t in zip(y, tahmin):
            tablo[g, t] += 1

print(egitim.classes)
print(tablo)


