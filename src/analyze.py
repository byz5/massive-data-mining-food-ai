import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

cls = classes(); mid = cal_mid(); _, y = load("test")
r = pd.read_csv("results/results.csv"); z = pd.read_csv("results/zero_shot.csv")
cols = [c for c in ["val", "top1", "per_class", "cal_mae"] if c in r]
g = r.groupby(["model", "cond"])[cols].agg(["mean", "std"]).round(4)
print(g); print(z[z.split == "test"])
g.to_csv("results/summary.csv")

def pcacc(model, cond):
    seeds = sorted(r[(r.model == model) & (r.cond == cond)].seed)
    return np.mean([[(p[y == c] == c).mean() for c in range(101)]
                    for p in [np.load(f"results/preds/{model}_{cond}_{s}.npy") for s in seeds]], axis=0)

fus = r[r.model.isin(["concat", "xattn"]) & r.cond.isin(["A", "B"])].groupby(["model", "cond"]).top1.mean()
bm, bc = fus.idxmax()
print("best fusion (main conditions A/B):", bm, bc)
diff = pcacc(bm, bc) - pcacc("photo", "none")
order = np.argsort(diff)
show = lambda ids: pd.DataFrame({"food": [cls[i] for i in ids], "delta_acc": diff[ids].round(3),
                                 "cal_mid": [mid[i] if mid is not None else None for i in ids]})
print("\nTop 10 improved:\n", show(order[::-1][:10]))
print("\nTop 10 worsened:\n", show(order[:10]))
show(order[::-1][:10]).to_csv("results/top10_improved.csv", index=False)
show(order[:10]).to_csv("results/top10_worsened.csv", index=False)

t = r.groupby(["model", "cond"]).top1.mean()
labels = [f"{m}\n{c}" for m, c in t.index] + list(z[z.split == "test"].model)
vals = list(t.values) + list(z[z.split == "test"].top1)
plt.figure(figsize=(14, 4)); plt.bar(labels, vals); plt.ylabel("Top-1 (test)")
plt.xticks(fontsize=7); plt.tight_layout(); plt.savefig("results/top1.png", dpi=150)