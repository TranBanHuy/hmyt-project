"""Hàm dùng chung: đọc dữ liệu, dựng tensor, đường dẫn, màu theo nhóm."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"

GROUPS = ["healthy", "ischaemia", "haemorrhage"]
COLORS = {"healthy": "#2e8b57", "ischaemia": "#1f6fb5", "haemorrhage": "#c0392b"}
REP_FREQS = [5, 100, 500, 1000, 2000]
RANDOM_STATE = 42


def patient_id(name):
    """Subject_01b -> Subject_01 (bỏ hậu tố a/b của lần đo lặp)."""
    return re.sub(r"[ab]$", "", str(name))


def _flatten(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        out = []
        for item in x:
            out.extend(_flatten(item))
        return out
    return [] if x is None else [int(x)]


def _to_array(record, field="VoltagesCleaned"):
    df = pd.DataFrame(record[field]).replace("_NaN_", np.nan)
    return df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def load_settings():
    with open(RAW_DIR / "EITSETTINGS.json", encoding="utf-8") as f:
        s = json.load(f)
    return (np.asarray(s["Freq"], float), np.asarray(s["Protocol"], int),
            np.asarray(s["ElectrodePosition"], float))


def load_dataset(force=False):
    """Trả về (X, meta, freq). X có shape (n_record, 930, 17), NaN = kênh bị loại.

    Lần đầu đọc từ EITDATA.json rồi lưu cache vào data/processed/.
    """
    cache_x, cache_m = PROC_DIR / "eit_tensor.npz", PROC_DIR / "eit_metadata.csv"
    freq, _, _ = load_settings()
    if cache_x.exists() and cache_m.exists() and not force:
        return np.load(cache_x)["X"], pd.read_csv(cache_m), freq

    with open(RAW_DIR / "EITDATA.json", encoding="utf-8") as f:
        records = json.load(f)
    X = np.stack([_to_array(r) for r in records])
    assert X.shape[1:] == (930, 17), X.shape
    meta = pd.DataFrame({
        "Record_Index": range(len(records)),
        "NameTag": [r["NameTag"] for r in records],
        "Patient_ID": [patient_id(r["NameTag"]) for r in records],
        "Classification": [r["Classification"] for r in records],
        "SubClassification": [r["SubClassification"] for r in records],
        "Diagnosis": [r.get("Diagnosis") for r in records],
        "Comments": [r.get("Comments") for r in records],
        # RemovedChannels đếm từ 1, chuyển về chỉ số 0
        "Removed_0based": [";".join(str(i - 1) for i in _flatten(r.get("RemovedChannels", [])))
                           for r in records],
    })
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_x, X=X)
    meta.to_csv(cache_m, index=False, encoding="utf-8-sig")
    return X, meta, freq


def removed_set(cell):
    return set() if pd.isna(cell) or cell == "" else {int(i) for i in str(cell).split(";")}


def patient_spectra(X, meta, freq):
    """Phổ trung bình theo bệnh nhân: trung bình kênh trong record, rồi gộp record a/b."""
    cols = [f"F_{int(f)}Hz" for f in freq]
    rec = pd.DataFrame(np.nanmean(X, axis=1), columns=cols)
    rec[["Patient_ID", "Classification"]] = meta[["Patient_ID", "Classification"]].values
    return rec.groupby(["Patient_ID", "Classification"], as_index=False)[cols].mean(), cols


def savefig(name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


def savetab(df, name, index=False):
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB_DIR / f"{name}.csv", index=index, encoding="utf-8-sig")


# Màu và nhãn cố định cho từng mô hình (dùng cho mọi biểu đồ so sánh mô hình)
MODEL_COLORS = {"LR": "#0072B2", "SVM_RBF": "#E69F00", "RF": "#009E73", "MLP_1layer": "#CC79A7", "ELM": "#D55E00"}
MODEL_LABELS = {"LR": "Hồi quy logistic", "SVM_RBF": "SVM RBF", "RF": "Random forest",
                "MLP_1layer": "MLP 1 lớp ẩn", "ELM": "ELM"}
