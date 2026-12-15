"""CV lồng 5 fold (giao thức của bài báo DNN) cho các bài toán chính. Kết quả: results/ml/nested_<task>.npz"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eit_ml as ml
from run_ml import load_tasks

if __name__ == "__main__":
    feats, pt, tasks = load_tasks()
    for name in ["B_all", "B_mid", "A_all"]:
        out = ml.ML_DIR / f"nested_{name}.npz"
        if out.exists():
            continue
        t = time.time()
        m, y_full = tasks[name]
        res = ml.nested_cv({k: v[m] for k, v in feats.items()}, y_full[m], outer_seeds=[0, 1, 2, 3, 4])
        np.savez_compressed(out, patients=pt.Patient_ID.values[m], **res)
        print(f"[{name}] xong trong {time.time() - t:.0f}s", flush=True)
