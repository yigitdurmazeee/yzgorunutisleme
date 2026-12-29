import json, os, random
from collections import Counter
from PIL import Image, ImageDraw

KOK = r"C:\meyve\coco"
SINIFLAR = ["Apple", "Pear", "Orange", "Banana", "Lemon"]
VAL_ORAN = 0.20

def oku(split):
    """labels.json okur; sınıfları 1-5 yapar, yolları KOK'e göre yazar."""
    with open(os.path.join(KOK, split, "labels.json"), encoding="utf8") as f:
        d = json.load(f)
    ad = {c["id"]: c["name"] for c in d["categories"]}
    kutular = {}
    for a in d["annotations"]:
        if ad[a["category_id"]] not in SINIFLAR:
            continue
        x, y, w, h = a["bbox"]
        if w < 1 or h < 1:
            continue
        grup = str(a.get("IsGroupOf", a.get("iscrowd", 0))).lower() in ("1", "1.0", "true")
        kutular.setdefault(a["image_id"], []).append({
            "category_id": SINIFLAR.index(ad[a["category_id"]]) + 1,
            "bbox": [x, y, w, h], "area": w * h, "iscrowd": int(grup)})
    return [{"file_name": f"{split}/data/{os.path.basename(g['file_name'])}",
             "width": g["width"], "height": g["height"],
             "kutular": kutular[g["id"]]}
            for g in d["images"] if g["id"] in kutular]

def say(liste):
    return Counter(k["category_id"] for g in liste for k in g["kutular"])

def yaz(ad, liste):
    d = {"images": [], "annotations": [],
         "categories": [{"id": i + 1, "name": s} for i, s in enumerate(SINIFLAR)]}
    for i, g in enumerate(liste, 1):
        d["images"].append({"id": i, "file_name": g["file_name"],
                            "width": g["width"], "height": g["height"]})
        for k in g["kutular"]:
            d["annotations"].append({"id": len(d["annotations"]) + 1, "image_id": i, **k})
    with open(os.path.join(KOK, ad + ".json"), "w", encoding="utf8") as f:
        json.dump(d, f)
    s = say(liste)
    grup = sum(k["iscrowd"] for g in liste for k in g["kutular"])
    print(ad, len(liste), "görüntü", {n: s[i + 1] for i, n in enumerate(SINIFLAR)}, "grup:", grup)

def kontrol_resmi(liste, yol):
    """12 görüntüyü kutularıyla tek resimde gösterir. Kırmızı: tek, mavi: grup."""
    tuval = Image.new("RGB", (4 * 400, 3 * 400), "white")
    for n, g in enumerate(random.Random(1).sample(liste, min(12, len(liste)))):
        im = Image.open(os.path.join(KOK, g["file_name"])).convert("RGB")
        ox, oy = im.width / g["width"], im.height / g["height"]
        o = min(400 / im.width, 400 / im.height)
        im = im.resize((int(im.width * o), int(im.height * o)))
        c = ImageDraw.Draw(im)
        for k in g["kutular"]:
            x, y, w, h = k["bbox"]
            r = "blue" if k["iscrowd"] else "red"
            c.rectangle([x * ox * o, y * oy * o, (x + w) * ox * o, (y + h) * oy * o], outline=r, width=3)
            c.text((x * ox * o + 5, y * oy * o + 5), SINIFLAR[k["category_id"] - 1], fill=r)
        tuval.paste(im, ((n % 4) * 400, (n // 4) * 400))
    tuval.save(yol)

if __name__ == "__main__":
    havuz = oku("train") + oku("validation")
    toplam, adet = say(havuz), int(len(havuz) * VAL_ORAN)
    en_iyi = None
    for tohum in range(300):          # sınıf oranları en dengeli bölmeyi seç
        l = havuz[:]
        random.Random(tohum).shuffle(l)
        s = say(l[:adet])
        fark = max(abs(s[c] / toplam[c] - VAL_ORAN) for c in toplam)
        if en_iyi is None or fark < en_iyi[0]:
            en_iyi = (fark, l)
    l = en_iyi[1]
    yaz("egitim", l[adet:])
    yaz("dogrulama", l[:adet])
    yaz("sinav", oku("test"))
    kontrol_resmi(l[adet:], os.path.join(KOK, "kontrol.jpg"))