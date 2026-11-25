import os, json
import numpy as np, pandas as pd
from pathlib import Path

F = Path("data/features_smoke" if os.environ.get("SMOKE") == "1" else "data/features")

def classes():
    return json.load(open(F / "classes.json"))

def load(split):
    d = np.load(F / f"{split}.npz")
    return d["x"], d["y"]

def cal_mid():
    p = Path("data/calories_final.csv")
    if not p.exists():
        return None
    df = pd.read_csv(p).set_index("food")
    return np.array([df.loc[c, "cal_mid"] for c in classes()])

def metrics(pred, y, mid=None):
    pc = np.array([(pred[y == c] == c).mean() if (y == c).any() else np.nan for c in range(101)])
    out = {"top1": float((pred == y).mean()), "per_class": float(np.nanmean(pc))}
    if mid is not None:
        out["cal_mae"] = float(np.abs(mid[pred] - mid[y]).mean())
    return out, pc