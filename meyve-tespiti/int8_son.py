import json, os
import numpy as np
import torch
from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
import egit, int8
from int8 import Kalibrasyon, OnnxModel, SET, yol

int8.KALIBRASYON = 20        # yüzdelik yöntemi çok RAM ister, az görüntü kullan

def yuzde(p):
    return {"calibrate_method": CalibrationMethod.Percentile,
            "extra_options": {"CalibPercentile": p}}

DENEMELER = {
    "minmax":     {},
    "yuzde99.99": yuzde(99.99),
    "yuzde99.995": yuzde(99.995),
    "a16w8":      {"activation_type": QuantType.QUInt16,
                   "extra_options": {"UseQDQContribOps": True}},
}

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    m = egit.model_kur()
    m.load_state_dict(torch.load(yol(".pt"), map_location="cpu"))
    m.eval()
    hazir = yol("_hazir.onnx")
    quant_pre_process(yol("_fp32.onnx"), hazir)
    sonuc = {}
    for ad, ek in DENEMELER.items():
        dosya = yol(f"_int8_{ad}.onnx")
        ayar = {"quant_format": QuantFormat.QDQ, "per_channel": True, "reduce_range": True,
                "activation_type": QuantType.QUInt8, "weight_type": QuantType.QInt8, **ek}
        quantize_static(hazir, dosya, Kalibrasyon(), **ayar)
        o = OnnxModel(dosya, m)
        map95, map50, _ = egit.olc(o, SET, "cpu")
        sonuc[ad] = {"mAP50-95": round(map95, 4), "mAP50": round(map50, 4),
                     "boyut_MB": round(os.path.getsize(dosya) / 1e6, 2), "ms": round(float(np.median(o.ms)), 1)}
        print(f">>> {ad:12} {sonuc[ad]}", flush=True)
        with open(yol("_int8_son.json"), "w", encoding="utf8") as f:
            json.dump(sonuc, f, indent=1)
    os.remove(hazir)