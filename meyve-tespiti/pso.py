import json, os, random
import torch
from egit import egit, CIKTI

PARCACIK, TUR = 5, 4       # 5 x 4 = 20 deneme
KISA_EPOCH = 15
FINAL, FINAL_EPOCH = 2, 40
W, C1, C2 = 0.6, 1.5, 1.5  # atalet, kendi en iyisi, sürünün en iyisi
KAYIT = os.path.join(CIKTI, "pso.json")

# Her boyut: (ad, alt, üst, logaritmik mi). lr ve weight_decay 10'un üssü olarak aranır
ALAN = [("lr", -2.5, -1.3, True),             # 0.003 - 0.05
        ("weight_decay", -5.0, -2.0, True),   # 0.00001 - 0.01
        ("kirpma", 0.0, 1.0, False),
        ("renk", 0.0, 0.5, False)]

def coz(x):
    """0-1 arasındaki konumu gerçek ayara çevirir."""
    a = {}
    for u, (ad, alt, ust, log) in zip(x, ALAN):
        d = alt + u * (ust - alt)
        a[ad] = round(10 ** d, 6) if log else round(d, 3)
    return a

def kodla(a):
    """Gerçek ayarı 0-1 arasındaki konuma çevirir."""
    x = []
    for ad, alt, ust, log in ALAN:
        d = torch.log10(torch.tensor(a[ad])).item() if log else a[ad]
        x.append((d - alt) / (ust - alt))
    return x

def puan(kayit, ad, ayar):
    """Eğitir, mAP döndürür. Daha önce yapıldıysa kayıttan okur."""
    if ad not in kayit:
        try:
            s = egit(ayar, ad)
            kayit[ad] = {"ayar": ayar, "map": s["mAP50-95"], "epoch": s["en_iyi_epoch"]}
        except RuntimeError as h:
            print("BASARISIZ:", ad, str(h)[:150])
            kayit[ad] = {"ayar": ayar, "map": 0.0, "epoch": 0}
            torch.cuda.empty_cache()
        with open(KAYIT, "w", encoding="utf8") as f:
            json.dump(kayit, f, indent=1)
    return kayit[ad]["map"]

if __name__ == "__main__":
    kayit = {}
    if os.path.exists(KAYIT):
        with open(KAYIT, encoding="utf8") as f:
            kayit = json.load(f)
    r = random.Random(7)
    n = len(ALAN)
    x = [[r.random() for _ in range(n)] for _ in range(PARCACIK)]
    x[0] = kodla({"lr": 0.01, "weight_decay": 5e-4, "kirpma": 0.5, "renk": 0.2})  # bilinen iyi ayar
    v = [[r.uniform(-0.2, 0.2) for _ in range(n)] for _ in range(PARCACIK)]
    pb, pb_puan = [p[:] for p in x], [-1.0] * PARCACIK   # her parçacığın en iyisi
    gb, gb_puan = x[0][:], -1.0                          # sürünün en iyisi

    for t in range(TUR):
        for i in range(PARCACIK):
            ayar = {**coz(x[i]), "epoch": KISA_EPOCH}
            print(f"\n=== Tur {t + 1}/{TUR}, parçacık {i + 1}/{PARCACIK} ===")
            p = puan(kayit, f"pso_{t}_{i}", ayar)
            if p > pb_puan[i]:
                pb[i], pb_puan[i] = x[i][:], p
            if p > gb_puan:
                gb, gb_puan = x[i][:], p
        print(f"\n*** Tur {t + 1} bitti, en iyi {gb_puan:.4f}  {coz(gb)}")
        for i in range(PARCACIK):
            for j in range(n):
                v[i][j] = (W * v[i][j] + C1 * r.random() * (pb[i][j] - x[i][j])
                           + C2 * r.random() * (gb[j] - x[i][j]))
                v[i][j] = max(-0.3, min(0.3, v[i][j]))          # hız sınırı
                x[i][j] = max(0.0, min(1.0, x[i][j] + v[i][j])) # alan sınırı

    def sirala(on_ek):
        return sorted(((k["map"], ad, k["ayar"]) for ad, k in kayit.items()
                       if ad.startswith(on_ek)), key=lambda s: -s[0])

    print("\n=== PSO siralamasi ===")
    for m, ad, a in sirala("pso_"):
        print(f"{m:.4f}  {ad}  {a}")
    for m, ad, a in sirala("pso_")[:FINAL]:
        print(f"\n=== Tam eğitim: {ad} ===")
        puan(kayit, "final_" + ad, {**a, "epoch": FINAL_EPOCH})
    print("\n=== SONUC (kirpma_05: 0.2914) ===")
    for m, ad, a in sirala("final_"):
        print(f"{m:.4f}  {ad}  {a}")