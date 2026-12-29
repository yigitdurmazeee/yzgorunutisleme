import json, os, random
import torch
from egit import egit, CIKTI, VARSAYILAN

DENEME = 20        # kısa deneme sayısı
KISA_EPOCH = 10    # kısa eğitim
FINAL = 3          # tam eğitime kalacak ayar sayısı
KAYIT = os.path.join(CIKTI, "random_search.json")

def rastgele_ayar(r):
    return {"lr": round(10 ** r.uniform(-3, -1), 5),             # 0.001 - 0.1
            "weight_decay": round(10 ** r.uniform(-5, -2), 6),   # 0.00001 - 0.01
            "batch": r.choice([8, 16, 32]),
            "renk": round(r.uniform(0.0, 0.5), 2)}

def calistir(kayit, ad, ayar):
    """Denemeyi yapar ve kaydeder. Daha önce yapıldıysa atlar."""
    if ad in kayit:
        return
    try:
        s = egit(ayar, ad)
        kayit[ad] = {"ayar": ayar, "map": s["mAP50-95"], "dk": s["sure_dk"]}
    except RuntimeError as h:             # kayıp sonsuz veya bellek yetmedi
        print("BASARISIZ:", ad, str(h)[:150])
        kayit[ad] = {"ayar": ayar, "map": 0.0, "dk": 0}
        torch.cuda.empty_cache()
    with open(KAYIT, "w", encoding="utf8") as f:
        json.dump(kayit, f, indent=1)

def sirala(kayit, on_ek):
    l = [(v["map"], ad, v["ayar"]) for ad, v in kayit.items() if ad.startswith(on_ek)]
    return sorted(l, key=lambda t: -t[0])

if __name__ == "__main__":
    kayit = {}
    if os.path.exists(KAYIT):
        with open(KAYIT, encoding="utf8") as f:
            kayit = json.load(f)
    r = random.Random(42)                 # aynı tohum = aynı ayar listesi
    ayarlar = [{k: VARSAYILAN[k] for k in ("lr", "weight_decay", "batch", "renk")}]
    ayarlar += [rastgele_ayar(r) for _ in range(DENEME - 1)]

    for i, a in enumerate(ayarlar):       # rs_00 varsayılan ayardır
        print(f"\n=== Kısa deneme {i + 1}/{DENEME} ===")
        calistir(kayit, f"rs_{i:02d}", {**a, "epoch": KISA_EPOCH})

    print("\n=== Kısa deneme sıralaması ===")
    for m, ad, a in sirala(kayit, "rs_"):
        print(f"{m:.4f}  {ad}  {a}")

    for m, ad, a in sirala(kayit, "rs_")[:FINAL]:
        print(f"\n=== Tam eğitim: {ad} ===")
        calistir(kayit, "final_" + ad, {**a, "epoch": VARSAYILAN["epoch"]})

    print("\n=== SONUC (referans 0.2642) ===")
    for m, ad, a in sirala(kayit, "final_"):
        print(f"{m:.4f}  {ad}  {a}")