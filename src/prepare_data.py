import json
import numpy as np
from pathlib import Path
from torchvision.datasets import Food101

ROOT = Path("data")
SEED = 42

train = Food101(root=ROOT, split="train", download=True)
test = Food101(root=ROOT, split="test", download=True)

# make the 90/10 split for training and stuff
labels = np.array(train._labels)
rng = np.random.default_rng(SEED)
train_idx, val_idx = [], []
for c in range(101):
    idx = rng.permutation(np.where(labels == c)[0])
    n_val = len(idx) // 10          # 75 per class
    val_idx += idx[:n_val].tolist()
    train_idx += idx[n_val:].tolist()

splits = Path("data/splits"); splits.mkdir(exist_ok=True)
json.dump({"train": train_idx, "val": val_idx}, open(splits / "split.json", "w"))
print(len(train_idx), len(val_idx), len(test))   # 675*101, 75*101, 25250

# gshow counts just so we know if we got everything
gray = low = 0
for img, _ in test:
    if img.mode != "RGB":
        gray += 1
    if min(img.size) < 224:
        low += 1
print("test grayscale:", gray, "low-res (<224):", low)