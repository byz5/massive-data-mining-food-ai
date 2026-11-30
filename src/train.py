import sys
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from pathlib import Path
from common import *

torch.set_num_threads(4)
H, EP, BS = 1024, 40, 128
ln = lambda x: Fn.layer_norm(x, (x.shape[-1],))
mlp = lambda i: nn.Sequential(nn.Linear(i, H), nn.ReLU(), nn.Dropout(0.3), nn.Linear(H, 101))

class Photo(nn.Module):
    def __init__(s): super().__init__(); s.f = mlp(512)
    def forward(s, x, t): return s.f(ln(x))

class TextOnly(nn.Module):
    def __init__(s): super().__init__(); s.f = mlp(512)
    def forward(s, x, t): return s.f(ln(t))

class Concat(nn.Module):
    def __init__(s): super().__init__(); s.f = mlp(1024)
    def forward(s, x, t): return s.f(torch.cat([ln(x), ln(t)], 1))

class XAttn(nn.Module):
    # photo is the query; the text vector is split into 8 tokens of 64 dims as keys/values
    def __init__(s, d=256, k=8):
        super().__init__()
        s.k = k; s.q = nn.Linear(512, d); s.kv = nn.Linear(512 // k, d)
        s.att = nn.MultiheadAttention(d, 4, batch_first=True); s.norm = nn.LayerNorm(d)
        s.f = nn.Sequential(nn.Linear(d, H), nn.ReLU(), nn.Dropout(0.3), nn.Linear(H, 101))
    def forward(s, x, t):
        p = s.q(ln(x)).unsqueeze(1)
        tk = s.kv(ln(t).view(len(t), s.k, -1))
        o, _ = s.att(p, tk, tk)
        return s.f(s.norm(p + o).squeeze(1))

MODELS = {"photo": Photo, "concat": Concat, "xattn": XAttn, "textonly": TextOnly}
tt = lambda a: torch.tensor(a)
D = {sp: load(sp) for sp in ["train", "val", "test"]}
TX = {sp: np.load(F / f"text_{sp}.npz") for sp in D}
mid = cal_mid()

def go(model, cond, seed):
    torch.manual_seed(seed)
    d = {sp: (tt(D[sp][0]), tt(TX[sp][cond]) if cond != "none" else tt(D[sp][0]), tt(D[sp][1]).long())
         for sp in D}
    m = MODELS[model]()
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
    xtr, ttr, ytr = d["train"]
    best, bpred = -1, None
    for ep in range(EP):
        m.train(); perm = torch.randperm(len(ytr))
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            loss = Fn.cross_entropy(m(xtr[b], ttr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            xv, tv, yv = d["val"]
            va = (m(xv, tv).argmax(1) == yv).float().mean().item()
            if va > best:
                best = va; xe, te, _ = d["test"]; bpred = m(xe, te).argmax(1).numpy()
    return best, bpred

seeds = [int(a) for a in sys.argv[1:]] or [0]
yte = D["test"][1]
Path("results/preds").mkdir(parents=True, exist_ok=True)
runs = [("photo", "none")] + [(m, c) for c in "ABC" for m in ["concat", "xattn", "textonly"]]
rows = []
for seed in seeds:
    for model, cond in runs:
        va, pred = go(model, cond, seed)
        m, _ = metrics(pred, yte, mid)
        np.save(f"results/preds/{model}_{cond}_{seed}.npy", pred)
        rows.append(dict(model=model, cond=cond, seed=seed, val=va, **m))
        print(rows[-1], flush=True)
out = Path("results/results.csv")
df = pd.DataFrame(rows)
if out.exists():
    df = pd.concat([pd.read_csv(out), df]).drop_duplicates(["model", "cond", "seed"], keep="last")
df.to_csv(out, index=False)