import json, os
from statistics import mean, stdev
from egit import egit, CIKTI

KAYIT = os.path.join(CIKTI, "tohum.json")
AYARLAR = {"kirpmasiz": {"kirpma": 0.0, "epoch": 10},   # kırpmasız en iyi süre
           "kirpmali": {"kirpma": 0.5, "epoch": 30}}    # şimdiye kadarki en iyi
TOHUMLAR = [1, 2, 3]

if __name__ == "__main__":
    kayit = {}
    if os.path.exists(KAYIT):
        with open(KAYIT, encoding="utf8") as f:
            kayit = json.load(f)
    for t in TOHUMLAR:
        for ad, ayar in AYARLAR.items():
            k = f"{ad}_t{t}"
            if k in kayit:
                continue
            print(f"\n=== {k} ===")
            kayit[k] = egit({**ayar, "tohum": t}, k)["mAP50-95"]
            with open(KAYIT, "w", encoding="utf8") as f:
                json.dump(kayit, f, indent=1)
    print("\n=== TOHUM SONUCU ===")
    for ad in AYARLAR:
        p = [kayit[f"{ad}_t{t}"] for t in TOHUMLAR]
        print(f"{ad:10} {p}  ortalama {mean(p):.4f}  std {stdev(p):.4f}")