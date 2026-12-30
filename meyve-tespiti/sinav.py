import json, os
from statistics import mean, stdev
import torch
import egit
from int8 import OnnxModel

SET = "sinav"

def yukle(ad):
    m = egit.model_kur()
    m.load_state_dict(torch.load(os.path.join(egit.CIKTI, ad + ".pt"), map_location="cpu"))
    return m.eval()

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    s = {}
    def kaydet(ad, r):
        s[ad] = {"mAP50-95": round(r[0], 4), "mAP50": round(r[1], 4), **r[2]}
        print(f"{ad:14} {s[ad]}", flush=True)

    kaydet("referans", egit.olc(yukle("referans"), SET, "cpu"))
    m = yukle("kirpma_05")
    kaydet("kirpma_fp32", egit.olc(m, SET, "cpu"))
    o = OnnxModel(os.path.join(egit.CIKTI, "kirpma_05_int8_yuzde99.995.onnx"), m)
    kaydet("kirpma_int8", egit.olc(o, SET, "cpu"))

    for grup in ("kirpmasiz", "kirpmali"):
        for t in (1, 2, 3):
            kaydet(f"{grup}_t{t}", egit.olc(yukle(f"{grup}_t{t}"), SET, "cpu"))
        p = [s[f"{grup}_t{t}"]["mAP50-95"] for t in (1, 2, 3)]
        s[grup + "_ortalama"] = {"mAP50-95": round(mean(p), 4), "std": round(stdev(p), 4)}
        print(f">>> {grup} ortalama {mean(p):.4f}  std {stdev(p):.4f}")
    with open(os.path.join(egit.CIKTI, "sinav.json"), "w", encoding="utf8") as f:
        json.dump(s, f, indent=1)