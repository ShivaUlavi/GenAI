"""
Downloads and standardizes 13 OpenML-CC18 datasets into data/raw/ for Phase 2D.
Uses parser='liac-arff' to avoid pandas ARFF integer-category quote-stripping errors.
"""

from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

OPENML_CC18_DATASETS = [
    {"data_id": 31,    "filename": "openml_credit_g.csv",          "label_map": {"bad": 0, "good": 1}},
    {"data_id": 15,    "filename": "openml_breast_w.csv",          "label_map": {"benign": 0, "malignant": 1}},
    {"data_id": 1510,  "filename": "openml_wdbc.csv",              "label_map": None},
    {"data_id": 1464,  "filename": "openml_blood_transfusion.csv", "label_map": None},
    {"data_id": 1480,  "filename": "openml_ilpd.csv",              "label_map": None},
    {"data_id": 1494,  "filename": "openml_qsar_biodeg.csv",       "label_map": None},
    {"data_id": 50,    "filename": "openml_tic_tac_toe.csv",       "label_map": {"negative": 0, "positive": 1}},
    {"data_id": 1462,  "filename": "openml_banknote.csv",          "label_map": None},
    {"data_id": 29,    "filename": "openml_credit_approval.csv",   "label_map": {"-": 0, "+": 1}},
    {"data_id": 44,    "filename": "openml_spambase.csv",          "label_map": None},
    {"data_id": 54,    "filename": "openml_vehicle.csv",           "label_map": None},
    {"data_id": 23,    "filename": "openml_cmc.csv",               "label_map": None},
    {"data_id": 40982, "filename": "openml_steel_plates.csv",      "label_map": None},
]


def prepare_all() -> None:
    for cfg in OPENML_CC18_DATASETS:
        out_path = RAW_DIR / cfg["filename"]
        if out_path.exists():
            print(f"Skipping {cfg['filename']} (already exists).")
            continue

        print(f"Fetching OpenML data_id={cfg['data_id']:<5} -> {cfg['filename']} ...")
        bunch = fetch_openml(data_id=cfg["data_id"], as_frame=True, parser="liac-arff")
        X = bunch.data.copy()
        y_raw = bunch.target.astype(str).str.strip()

        if cfg["label_map"] is not None and set(y_raw.unique()).issubset(cfg["label_map"].keys()):
            y = y_raw.map(cfg["label_map"]).astype(int)
        else:
            classes = sorted(y_raw.unique().tolist())
            mapping = {cls: idx for idx, cls in enumerate(classes)}
            y = y_raw.map(mapping).astype(int)

        df = pd.concat([X, y.rename("target")], axis=1)
        df.to_csv(out_path, index=False)

        n_cat = len(X.select_dtypes(include=["object", "category", "string"]).columns)
        n_num = len(X.select_dtypes(include=["number"]).columns)
        n_miss = int(X.isna().sum().sum())
        n_cls = int(y.nunique())
        print(
            f"  Saved {out_path.name:<30} | shape={str(df.shape):<12} | "
            f"num={n_num:<2} cat={n_cat:<2} miss={n_miss:<4} classes={n_cls}"
        )


if __name__ == "__main__":
    prepare_all()
    print("\nAll 13 OpenML-CC18 datasets ready in data/raw/ (15 total with Diabetes + California Housing).")