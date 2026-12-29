import os, glob
os.environ["FIFTYONE_DATABASE_DIR"] = r"C:\meyve\db"
os.environ["FIFTYONE_DATASET_ZOO_DIR"] = r"C:\meyve\zoo"

import pandas as pd
import fiftyone as fo
import fiftyone.zoo as foz
import fiftyone.utils.openimages as oi

SINIFLAR = ["Apple", "Pear", "Orange", "Banana", "Lemon"]
ADET = {"train": 2000, "validation": 300, "test": 300}

orijinal_oku = oi._parse_csv

def az_ram_oku(filename, dataframe=False, index_col=None):
    # Büyük etiket dosyasını parça parça okur, yalnızca meyveleri tutar
    if not dataframe:
        return orijinal_oku(filename, dataframe, index_col)
    yol = glob.glob(r"C:\meyve\zoo\**\metadata\classes.csv", recursive=True)[0]
    kodlar = {s[0] for s in orijinal_oku(yol) if s[1] in SINIFLAR}
    parcalar = pd.read_csv(filename, index_col=index_col, chunksize=200_000)
    return pd.concat([p[p["LabelName"].isin(kodlar)] for p in parcalar],
                     ignore_index=True)

oi._parse_csv = az_ram_oku

if __name__ == "__main__":
    for split, n in ADET.items():
        ds = foz.load_zoo_dataset(
            "open-images-v7", split=split,
            label_types=["detections"], classes=SINIFLAR,
            only_matching=True, max_samples=n, shuffle=True, seed=0,
            dataset_name=f"meyve-{split}", drop_existing_dataset=True)
        ds.export(
            export_dir=rf"C:\meyve\coco\{split}",
            dataset_type=fo.types.COCODetectionDataset,
            label_field="ground_truth", classes=SINIFLAR)
        print(split, ds.count_values("ground_truth.detections.label"))