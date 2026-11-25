import json, os
import numpy as np, torch
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import Food101
from transformers import CLIPModel
from tqdm import tqdm

SMOKE = os.environ.get("SMOKE") == "1"
OUT = Path("data/features_smoke" if SMOKE else "data/features")
TR_PER, VA_PER = (5, 5) if SMOKE else (300, 25)

def pick(labels, pool, n, rng):
    pool = np.array(pool); out = []
    for c in range(101):
        out += list(rng.permutation(pool[labels[pool] == c])[:n])
    return np.array(sorted(out))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                    T.ToTensor(),
                    T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])
    train = Food101("data", split="train", transform=tf)
    test = Food101("data", split="test", transform=tf)
    json.dump(train.classes, open(OUT / "classes.json", "w"))
    s = json.load(open("data/splits/split.json"))
    rng = np.random.default_rng(42)
    ltr = np.array(train._labels)
    jobs = {"val": (train, pick(ltr, s["val"], VA_PER, rng)),
            "train": (train, pick(ltr, s["train"], TR_PER, rng)),
            "test": (test, np.arange(0, len(test), 125) if SMOKE else np.arange(len(test)))}
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    for name, (ds, idx) in jobs.items():
        if (OUT / f"{name}.npz").exists():
            continue
        dl = DataLoader(Subset(ds, idx), batch_size=64, num_workers=2)
        xs = []
        with torch.no_grad():
            for b, _ in tqdm(dl, desc=name):
                f = model.get_image_features(pixel_values=b)
                f = getattr(f, "pooler_output", f)
                xs.append(torch.nn.functional.normalize(f, dim=-1))
        np.savez(OUT / f"{name}.npz", x=torch.cat(xs).numpy(), y=np.array(ds._labels)[idx], idx=idx)

if __name__ == "__main__":
    main()