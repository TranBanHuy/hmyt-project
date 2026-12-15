"""Chạy thí nghiệm ML và lưu vào results/ml/. Có thể ngắt và chạy tiếp (kết quả hoán vị được lưu dần).

    python src/run_ml.py                 # chạy đến khi xong (khoảng 30 đến 40 phút trên 1 CPU)
    python src/run_ml.py --budget 240    # dừng sau ~240 giây, chạy lại để tiếp tục
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eit_ml as ml
import eit_utils as u

N_PERM, SEEDS_OBS, SEEDS_PERM, N_SPLITS = 100, list(range(10)), [0, 1, 2], 4


def load_tasks():
    d = np.load(u.PROC_DIR / "eit_clean.npz", allow_pickle=True)
    _, meta, _ = u.load_dataset()
    _, protocol, electrodes = u.load_settings()
    feats, pids = ml.patient_features(d["X_clean"], d["keep_channel"], d["frequencies"], protocol, electrodes, meta)
    pt = ml.patient_table(meta).set_index("Patient_ID").loc[pids].reset_index()
    tasks = {}
    for ref_name, ref_mask in [("all", np.ones(len(pt), bool)), ("mid", (pt.Reference == "Middle").values)]:
        a = ref_mask
        tasks[f"A_{ref_name}"] = (a, (pt.Classification != "healthy").astype(int).values)
        b = ref_mask & (pt.Classification != "healthy").values
        tasks[f"B_{ref_name}"] = (b, (pt.Classification == "haemorrhage").astype(int).values)
    return feats, pt, tasks


def main(budget):
    t0 = time.time()
    ml.ML_DIR.mkdir(parents=True, exist_ok=True)
    feats, pt, tasks = load_tasks()
    for name, (m, y_full) in tasks.items():
        F = {k: v[m] for k, v in feats.items()}
        y = y_full[m]
        grid_f = ml.ML_DIR / f"{name}_grid.csv"
        if not grid_f.exists():
            tab, store = ml.run_grid(F, y, SEEDS_OBS, N_SPLITS)
            tab.to_csv(grid_f, index=False)
            np.savez_compressed(ml.ML_DIR / f"{name}_oof.npz", patients=pt.Patient_ID.values[m], y=y,
                                **{f"{fs}|{mn}|S": S for (fs, mn), (S, P) in store.items()},
                                **{f"{fs}|{mn}|P": P for (fs, mn), (S, P) in store.items()})
            obs3 = max(np.mean([ml.roc_auc_score(y, s) for s in S[:len(SEEDS_PERM)]]) for S, _ in store.values())
            (ml.ML_DIR / f"{name}_obs3.txt").write_text(str(obs3))
            print(f"[{name}] quan sát xong, n={m.sum()}, {time.time() - t0:.0f}s", flush=True)
        perm_f = ml.ML_DIR / f"{name}_perm.npy"
        perm = list(np.load(perm_f)) if perm_f.exists() else []
        while len(perm) < N_PERM:
            if time.time() - t0 > budget:
                print(f"Hết thời gian: [{name}] {len(perm)}/{N_PERM} hoán vị. Chạy lại để tiếp tục.")
                return False
            rng = np.random.default_rng(1000 + len(perm))
            perm.append(ml.perm_max_auc(F, y, SEEDS_PERM, N_SPLITS, rng))
            if len(perm) % 5 == 0:
                np.save(perm_f, np.array(perm))
        np.save(perm_f, np.array(perm))
        print(f"[{name}] hoán vị xong ({N_PERM})", flush=True)
    print("Đã xong toàn bộ.")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=1e9)
    main(ap.parse_args().budget)
