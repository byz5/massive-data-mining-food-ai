import numpy as np, pandas as pd
from pathlib import Path
from common import *

T = np.load(F / "text_class.npz")
mid = cal_mid()
rows = []
Path("results/preds").mkdir(parents=True, exist_ok=True)
for sp in ["val", "test"]:
    x, y = load(sp)
    for name, W in [("zs_classname", T["C"]), ("zs_vague", T["Bproto"])]:
        pred = (x @ W.T).argmax(1)
        m, _ = metrics(pred, y, mid)
        rows.append(dict(model=name, split=sp, **m))
        if sp == "test":
            np.save(f"results/preds/{name}.npy", pred)
df = pd.DataFrame(rows)
print(df)
df.to_csv("results/zero_shot.csv", index=False)