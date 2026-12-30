import json, os
import numpy as np
import onnx
import torch
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
import egit
from int8 import Kalibrasyon, OnnxModel, SET, yol

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    m = egit.model_kur()
    m.load_state_dict(torch.load(yol(".pt"), map_location="cpu"))
    m.eval()
    hazir = yol("_hazir.onnx")
    quant_pre_process(yol("_fp32.onnx"), hazir)
    # Başlıktaki son Conv katmanları: sınıf puanı ve kutu değerini üretenler
    son = [n.name for n in onnx.load(hazir).graph.node
           if n.op_type == "Conv" and "head" in n.name and n.name.endswith(".1/Conv")]
    print("Başlıktaki son katman sayısı:", len(son))

    DENEMELER = {
        "ilk":            {},
        "7bit":           {"reduce_range": True},
        "7bit_son_fp32":  {"reduce_range": True, "nodes_to_exclude": son},
        "7bit_conv":      {"reduce_range": True, "op_types_to_quantize": ["Conv"]},
        "7bit_conv_son":  {"reduce_range": True, "op_types_to_quantize": ["Conv"], "nodes_to_exclude": son},
        "8bit_conv_son":  {"op_types_to_quantize": ["Conv"], "nodes_to_exclude": son},
    }
    sonuc = {}
    for ad, ek in {"fp32": None, **DENEMELER}.items():
        dosya = yol("_fp32.onnx") if ek is None else yol(f"_int8_{ad}.onnx")
        if ek is not None:
            quantize_static(hazir, dosya, Kalibrasyon(), quant_format=QuantFormat.QDQ, per_channel=True,
                            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, **ek)
        o = OnnxModel(dosya, m)
        map95, map50, _ = egit.olc(o, SET, "cpu")
        sonuc[ad] = {"mAP50-95": round(map95, 4), "mAP50": round(map50, 4),
                     "boyut_MB": round(os.path.getsize(dosya) / 1e6, 2), "ms": round(float(np.median(o.ms)), 1)}
        print(f"{ad:15} {sonuc[ad]}", flush=True)
    os.remove(hazir)
    with open(yol("_int8_denemeler.json"), "w", encoding="utf8") as f:
        json.dump(sonuc, f, indent=1)