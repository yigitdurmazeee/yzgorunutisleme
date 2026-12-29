import os
os.environ["TORCH_HOME"] = r"C:\meyve\torch"   # ağırlıklar buraya iner
import contextlib, csv, io, json, random, time
from functools import partial
import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights)
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from torchvision.transforms import v2
from torchvision import tv_tensors

KOK = r"C:\meyve\coco"
KUCUK = r"C:\meyve\kucuk320"
CIKTI = r"C:\meyve\sonuc"
SINIFLAR = ["Apple", "Pear", "Orange", "Banana", "Lemon"]
BOY = 320

# Optimizasyonda arayacağımız ayarlar
VARSAYILAN = {"lr": 0.01, "weight_decay": 5e-4, "batch": 16,
              "epoch": 30, "renk": 0.2, "tohum": 0, "kirpma": 0.0,}

class Meyve(torch.utils.data.Dataset):
    def __init__(self, ad, egitim, renk=0.0, kirpma=0.0):
        with open(os.path.join(KOK, ad + ".json"), encoding="utf8") as f:
            d = json.load(f)
        self.kutu = {g["id"]: [] for g in d["images"]}
        for a in d["annotations"]:
            if not a["iscrowd"]:              # yığın kutularıyla eğitme
                self.kutu[a["image_id"]].append(a)
        self.img = [g for g in d["images"] if self.kutu[g["id"]] or not egitim]
        self.egitim = egitim
        self.renk = v2.ColorJitter(renk, renk, renk)
        self.kirpma = kirpma
        self.kirp = v2.Compose([v2.RandomIoUCrop(), v2.SanitizeBoundingBoxes(),
                                v2.Resize((BOY, BOY), antialias=True)])

    def __len__(self):
        return len(self.img)

    def __getitem__(self, i):
        g = self.img[i]
        yol = os.path.join(KUCUK, os.path.basename(g["file_name"]))
        if not os.path.exists(yol):           # ilk seferde küçültüp sakla
            Image.open(os.path.join(KOK, g["file_name"])).convert("RGB") \
                 .resize((BOY, BOY)).save(yol, quality=95)
        x = torch.from_numpy(np.array(Image.open(yol))).permute(2, 0, 1)
        ox, oy = BOY / g["width"], BOY / g["height"]
        # COCO [x, y, en, boy] -> torchvision [x1, y1, x2, y2]
        k = torch.tensor([[a["bbox"][0] * ox, a["bbox"][1] * oy,
                           (a["bbox"][0] + a["bbox"][2]) * ox,
                           (a["bbox"][1] + a["bbox"][3]) * oy]
                          for a in self.kutu[g["id"]]], dtype=torch.float32).reshape(-1, 4)
        s = torch.tensor([a["category_id"] for a in self.kutu[g["id"]]], dtype=torch.int64)
        if self.egitim:
            x = self.renk(x)
            if random.random() < 0.5:         # yatay çevirme
                x = x.flip(-1)
                k[:, [0, 2]] = BOY - k[:, [2, 0]]
            if random.random() < self.kirpma:  # rastgele bölge kes, büyüt
                h = {"boxes": tv_tensors.BoundingBoxes(k, format="XYXY", canvas_size=(BOY, BOY)),
                     "labels": s}
                x, h = self.kirp(tv_tensors.Image(x), h)
                x, k, s = x.as_subclass(torch.Tensor), h["boxes"].as_subclass(torch.Tensor), h["labels"]
        return x.float() / 255, {"boxes": k, "labels": s}, g

def topla(b):
    return tuple(zip(*b))

def model_kur():
    m = ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1)
    kanal = det_utils.retrieve_out_channels(m.backbone, (BOY, BOY))
    m.head.classification_head = SSDLiteClassificationHead(
        kanal, m.anchor_generator.num_anchors_per_location(), len(SINIFLAR) + 1,
        partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03))
    return m

@torch.no_grad()
def olc(m, ad, cihaz):
    """COCO ölçütleri: mAP50-95, mAP50 ve sınıf başına AP."""
    m.eval()
    dl = torch.utils.data.DataLoader(Meyve(ad, False), 16, collate_fn=topla)
    tahmin = []
    for x, _, bilgi in dl:
        for c, g in zip(m([t.to(cihaz) for t in x]), bilgi):
            ox, oy = g["width"] / BOY, g["height"] / BOY
            for (x1, y1, x2, y2), s, p in zip(c["boxes"].tolist(), c["labels"].tolist(), c["scores"].tolist()):
                tahmin.append({"image_id": g["id"], "category_id": s, "score": p,
                               "bbox": [x1 * ox, y1 * oy, (x2 - x1) * ox, (y2 - y1) * oy]})
    if not tahmin:
        return 0.0, 0.0, {s: 0.0 for s in SINIFLAR}
    with contextlib.redirect_stdout(io.StringIO()):
        gercek = COCO(os.path.join(KOK, ad + ".json"))
        e = COCOeval(gercek, gercek.loadRes(tahmin), "bbox")
        e.evaluate(); e.accumulate(); e.summarize()
    p = e.eval["precision"][:, :, :, 0, 2]    # [IoU, recall, sınıf]
    return float(e.stats[0]), float(e.stats[1]), \
           {s: round(float(p[:, :, i].mean()), 3) for i, s in enumerate(SINIFLAR)}

def egit(ayar, ad="referans"):
    a = {**VARSAYILAN, **ayar}
    random.seed(a["tohum"]); np.random.seed(a["tohum"]); torch.manual_seed(a["tohum"])
    os.makedirs(KUCUK, exist_ok=True); os.makedirs(CIKTI, exist_ok=True)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    amp = cihaz == "cuda"
    print("Cihaz:", cihaz, "| Ayar:", a)
    dl = torch.utils.data.DataLoader(Meyve("egitim", True, a["renk"], a["kirpma"]), a["batch"],
                                     shuffle=True, drop_last=True, collate_fn=topla)
    m = model_kur().to(cihaz)
    opt = torch.optim.SGD(m.parameters(), a["lr"], momentum=0.9, weight_decay=a["weight_decay"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a["lr"], total_steps=a["epoch"] * len(dl), pct_start=0.1)
    olcek = torch.amp.GradScaler("cuda", enabled=amp)
    yol, en_iyi, t0 = os.path.join(CIKTI, ad + ".pt"), None, time.time()
    for ep in range(1, a["epoch"] + 1):
        m.train(); toplam = 0.0
        for x, y, _ in dl:
            x = [t.to(cihaz) for t in x]
            y = [{k: v.to(cihaz) for k, v in t.items()} for t in y]
            with torch.autocast(cihaz, enabled=amp):
                kayip = sum(m(x, y).values())
            if not torch.isfinite(kayip):
                raise RuntimeError("Kayıp sonsuz oldu, lr değerini düşür")
            opt.zero_grad(); olcek.scale(kayip).backward()
            olcek.step(opt); olcek.update(); sch.step()
            toplam += kayip.item()
        satir = f"epoch {ep}/{a['epoch']}  kayıp {toplam / len(dl):.3f}"
        if ep % 5 == 0 or ep == a["epoch"]:
            map95, map50, sinif = olc(m, "dogrulama", cihaz)
            satir += f"  mAP50-95 {map95:.3f}  mAP50 {map50:.3f}"
            if en_iyi is None or map95 > en_iyi[0]:
                en_iyi = (map95, map50, sinif, ep)
                torch.save(m.state_dict(), yol)
        print(satir, f" [{(time.time() - t0) / 60:.1f} dk]", flush=True)
    sonuc = {"ad": ad, **a, "mAP50-95": round(en_iyi[0], 4), "mAP50": round(en_iyi[1], 4),
             "en_iyi_epoch": en_iyi[3], "sure_dk": round((time.time() - t0) / 60, 1),
             "boyut_MB": round(os.path.getsize(yol) / 1e6, 1), **en_iyi[2]}
    csv_yol = os.path.join(CIKTI, "denemeler_v2.csv")
    yeni = not os.path.exists(csv_yol)
    with open(csv_yol, "a", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, sonuc.keys())
        if yeni:
            w.writeheader()
        w.writerow(sonuc)
    print("SONUC", sonuc)
    return sonuc

if __name__ == "__main__":
    egit({"kirpma": 0.5}, "kirpma_05")