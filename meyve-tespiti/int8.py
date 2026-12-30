import json, os, time
import numpy as np
import torch
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torchvision.models.detection.image_list import ImageList
import egit

MODEL = "kirpma_05"          # sonuc klasöründeki .pt dosyası
SET = "dogrulama"            # en sonda bir kez "sinav" yapılacak
KALIBRASYON = 200            # aralık ölçümü için eğitim görüntüsü sayısı
yol = lambda ek: os.path.join(egit.CIKTI, MODEL + ek)

class Cekirdek(torch.nn.Module):
    """Modelin yalnızca sinir ağı kısmı. Kutu seçme (NMS) dışarıda kalır."""
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, x):
        c = self.m.head(list(self.m.backbone(x).values()))
        return c["cls_logits"], c["bbox_regression"]

def hazirla(t):
    """0-1 arası görüntüyü modelin beklediği -1 ile 1 arasına getirir."""
    return ((t - 0.5) / 0.5).unsqueeze(0).numpy()

class Kalibrasyon(CalibrationDataReader):
    def __init__(self):
        d = egit.Meyve("egitim", False)
        n = min(KALIBRASYON, len(d))
        self.it = iter([{"x": hazirla(d[i][0])} for i in range(0, len(d), len(d) // n)][:n])
    def get_next(self):
        return next(self.it, None)

class OnnxModel:
    """ONNX dosyasını egit.olc() ile ölçülebilir hale getirir."""
    def __init__(self, dosya, m):
        self.o = ort.InferenceSession(dosya, providers=["CPUExecutionProvider"])
        self.m, self.ms = m, []
        x = torch.zeros(1, 3, egit.BOY, egit.BOY)
        self.capa = m.anchor_generator(ImageList(x, [(egit.BOY, egit.BOY)]), list(m.backbone(x).values()))
    def eval(self):
        return self
    def __call__(self, liste):
        s = []
        for t in liste:
            x = hazirla(t)
            t0 = time.perf_counter()
            c, k = self.o.run(None, {"x": x})
            self.ms.append((time.perf_counter() - t0) * 1000)
            s += self.m.postprocess_detections(
                {"cls_logits": torch.from_numpy(c), "bbox_regression": torch.from_numpy(k)},
                self.capa, [(egit.BOY, egit.BOY)])
        return s

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    m = egit.model_kur()
    m.load_state_dict(torch.load(yol(".pt"), map_location="cpu"))
    m.eval()
    torch.onnx.export(Cekirdek(m), torch.zeros(1, 3, egit.BOY, egit.BOY), yol("_fp32.onnx"),
                      input_names=["x"], output_names=["sinif", "kutu"],
                      opset_version=17, dynamo=False)
    quant_pre_process(yol("_fp32.onnx"), yol("_hazir.onnx"))
    print("Kalibrasyon yapılıyor...")
    quantize_static(yol("_hazir.onnx"), yol("_int8.onnx"), Kalibrasyon(),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    os.remove(yol("_hazir.onnx"))

    sonuc = {}
    p = egit.olc(m, SET, "cpu")
    print(f"PyTorch    mAP50-95 {p[0]:.4f}  mAP50 {p[1]:.4f}")
    for ad in ("fp32", "int8"):
        o = OnnxModel(yol(f"_{ad}.onnx"), m)
        map95, map50, sinif = egit.olc(o, SET, "cpu")
        sonuc[ad] = {"mAP50-95": round(map95, 4), "mAP50": round(map50, 4),
                     "boyut_MB": round(os.path.getsize(yol(f"_{ad}.onnx")) / 1e6, 2),
                     "ms": round(float(np.median(o.ms)), 1), **sinif}
        print(f"ONNX {ad}  {sonuc[ad]}")
    with open(yol(f"_int8_{SET}.json"), "w", encoding="utf8") as f:
        json.dump(sonuc, f, indent=1)