import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import *

class B1WideHead(nn.Module):
    """Photo-only MLP head (~1.15M params)."""

    def __init__(self, hidden: int = 1878, dropout: float = 0.2) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(512, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 101),
        )

    def forward(self, image_features: torch.Tensor, *_) -> torch.Tensor:
        return self.mlp(image_features)


SEED = 42
EPOCHS = 20
BATCH = 256
LR = 1e-3


def main():
    device = torch.device("cuda:0")
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # frozen CLIP image features, already extracted by extract_features.py
    x_tr, y_tr = load("train")
    x_va, y_va = load("val")
    xtr = torch.from_numpy(np.ascontiguousarray(x_tr)).to(device)
    ytr = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    xva = torch.from_numpy(np.ascontiguousarray(x_va)).to(device)
    yva = torch.from_numpy(y_va.astype(np.int64)).to(device)

    head = B1WideHead().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    dl = DataLoader(TensorDataset(xtr, ytr), batch_size=BATCH, shuffle=True)

    head.train()
    for epoch in range(EPOCHS):
        total = correct = 0
        loss_sum = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            logits = head(xb)
            loss = lossf(logits, yb)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(xb)
            correct += int((logits.argmax(1) == yb).sum())
            total += len(xb)
        print(f"epoch {epoch + 1:02d}  train_acc {correct / total:.4f}  loss {loss_sum / total:.4f}")

    # evaluate on validation split only
    head.eval()
    with torch.no_grad():
        pred = head(xva).argmax(1).cpu().numpy()
    m, _ = metrics(pred, y_va, cal_mid())
    row = dict(model="photo_only_b1wide", split="val", **m)
    df = pd.DataFrame([row])
    print(df.to_string(index=False))
    Path("results/preds").mkdir(parents=True, exist_ok=True)
    df.to_csv("results/photo_only.csv", index=False)
    np.save("results/preds/photo_only_val.npy", pred)
    torch.save(head.state_dict(), "results/photo_only_head.pt")
    print(f"params: {sum(p.numel() for p in head.parameters()):,}  -> results/photo_only.csv, "
          f"results/preds/photo_only_val.npy, results/photo_only_head.pt")


if __name__ == "__main__":
    main()