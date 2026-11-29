import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from ._fusion_utils import drop_text
    from .common import load, cal_mid, metrics
except ImportError:
    from _fusion_utils import drop_text
    from common import load, cal_mid, metrics


class M1AddHead(nn.Module):
    """Add projected text features to image features before classification."""

    def __init__(
        self,
        hidden: int = 1451,
        dropout: float = 0.2,
        modality_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.modality_dropout = modality_dropout
        self.text_proj = nn.Linear(512, 512, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(512, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 101),
        )

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        text_zeroed: bool = False,
    ) -> torch.Tensor:
        if text_zeroed:
            text_features = torch.zeros_like(text_features)
        else:
            text_features = drop_text(
                text_features, self.modality_dropout, self.training
            )
        return self.mlp(image_features + self.text_proj(text_features))


SEED = 42
EPOCHS = 20
BATCH = 256
LR = 1e-3
TEXT_VARIANTS = {
    "classname": "C",
    "vague": "B",
}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to train M1AddHead")

    device = torch.device("cuda:0")
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    x_tr, y_tr = load("train")
    x_va, y_va = load("val")
    text_tr = np.load("data/features/text_train.npz")
    text_va = np.load("data/features/text_val.npz")

    xtr = torch.from_numpy(np.ascontiguousarray(x_tr)).to(device)
    ytr = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    xva = torch.from_numpy(np.ascontiguousarray(x_va)).to(device)
    yva = torch.from_numpy(y_va.astype(np.int64)).to(device)

    rows = []
    Path("results/preds").mkdir(parents=True, exist_ok=True)

    for variant_name, text_key in TEXT_VARIANTS.items():
        torch.manual_seed(SEED)
        np.random.seed(SEED)

        ttr = torch.from_numpy(
            np.ascontiguousarray(text_tr[text_key])
        ).to(device)
        dva = torch.from_numpy(
            np.ascontiguousarray(text_va[text_key])
        ).to(device)

        head = M1AddHead().to(device)
        opt = torch.optim.AdamW(
            head.parameters(), lr=LR, weight_decay=1e-4
        )
        lossf = nn.CrossEntropyLoss()
        dl = DataLoader(
            TensorDataset(xtr, ttr, ytr),
            batch_size=BATCH,
            shuffle=True,
        )

        head.train()
        for epoch in range(EPOCHS):
            total = correct = 0
            loss_sum = 0.0
            for xb, tb, yb in dl:
                opt.zero_grad()
                logits = head(xb, tb)
                loss = lossf(logits, yb)
                loss.backward()
                opt.step()

                loss_sum += loss.item() * len(xb)
                correct += int((logits.argmax(1) == yb).sum())
                total += len(xb)
            print(
                f"{variant_name} epoch {epoch + 1:02d}  "
                f"train_acc {correct / total:.4f}  "
                f"loss {loss_sum / total:.4f}"
            )

        head.eval()
        with torch.no_grad():
            pred = head(xva, dva).argmax(1).cpu().numpy()

        metrics_row, _ = metrics(pred, y_va, cal_mid())
        rows.append(
            dict(
                model=f"m1_add_{variant_name}",
                split="val",
                **metrics_row,
            )
        )

        pred_path = f"results/preds/m1_add_{variant_name}_val.npy"
        head_path = f"results/m1_add_{variant_name}_head.pt"
        np.save(pred_path, pred)
        torch.save(head.state_dict(), head_path)
        print(
            f"{variant_name}: "
            f"top1={metrics_row['top1']:.4f}, "
            f"per_class={metrics_row['per_class']:.4f}, "
            f"cal_mae={metrics_row['cal_mae']:.4f}"
        )
        print(f"  -> {pred_path}, {head_path}")

    df = pd.DataFrame(rows)
    df.to_csv("results/m1_add.csv", index=False)
    print(df.to_string(index=False))
    print(
        f"params: {sum(p.numel() for p in M1AddHead().parameters()):,}"
        f"  -> results/m1_add.csv"
    )


if __name__ == "__main__":
    main()
