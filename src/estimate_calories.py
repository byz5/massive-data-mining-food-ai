from pathlib import Path
import argparse

import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"
TABLE_PATH = Path(__file__).resolve().parent.parent / "data" / "calories_final.csv"


def load_calorie_table():
    if not TABLE_PATH.is_file():
        raise FileNotFoundError(
            f"Could not find {TABLE_PATH}. Run this script from the project root "
            "after making sure data/calories_final.csv exists."
        )

    table = pd.read_csv(TABLE_PATH)
    required = {"food", "cal_per_100g", "assumed_portion_g"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Calorie table is missing columns: {', '.join(sorted(missing))}")

    table["food"] = table["food"].fillna("").astype(str).str.strip()
    for column in ("cal_per_100g", "assumed_portion_g"):
        table[column] = pd.to_numeric(table[column], errors="coerce")

    invalid = (
        table["food"].eq("")
        | table["cal_per_100g"].isna()
        | table["assumed_portion_g"].isna()
        | (table["cal_per_100g"] <= 0)
        | (table["assumed_portion_g"] <= 0)
    )
    if invalid.any():
        bad_foods = table.loc[invalid, "food"].tolist()
        raise ValueError(f"Fix invalid calorie-table rows before estimating: {bad_foods}")
    if table["food"].duplicated().any():
        duplicates = table.loc[table["food"].duplicated(keep=False), "food"].tolist()
        raise ValueError(f"Calorie table has duplicate food labels: {duplicates}")

    return table.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(
        description="Recognize a Food-101 food category and estimate calories for its reference serving."
    )
    parser.add_argument("image", type=Path, help="Path to a food photo")
    parser.add_argument("--top-k", type=int, default=3, help="Number of likely labels to show (default: 3)")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if not args.image.is_file():
        raise FileNotFoundError(f"Image not found: {args.image}")

    table = load_calorie_table()
    labels = table["food"].tolist()
    prompts = [f"a photo of {food.replace('_', ' ')}, a type of food" for food in labels]

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Loading CLIP on {device}; the model downloads the first time it runs...")
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()

    with Image.open(args.image) as opened_image:
        image = opened_image.convert("RGB")

    inputs = processor(
        text=prompts,
        images=image,
        return_tensors="pt",
        padding=True,
    )
    inputs = {name: tensor.to(device) for name, tensor in inputs.items()}

    with torch.inference_mode():
        scores = model(**inputs).logits_per_image[0].softmax(dim=-1)

    count = min(args.top_k, len(labels))
    ranked = torch.argsort(scores, descending=True)[:count].tolist()

    print("\nLikely foods (CLIP scores are relative, not calibrated probabilities):")
    for rank, index in enumerate(ranked, start=1):
        row = table.iloc[index]
        score = scores[index].item() * 100
        print(f"{rank}. {row['food'].replace('_', ' ')} — {score:.1f}% relative score")

    best = table.iloc[ranked[0]]
    calories = best["cal_per_100g"] * best["assumed_portion_g"] / 100
    print(f"\nEstimated calories: about {calories:.0f} kcal")
    print(
        f"Based on the table's assumed serving of {best['assumed_portion_g']:.0f} g "
        f"({best['cal_per_100g']:.0f} kcal per 100 g)."
    )
    print("This does not measure the actual portion size; treat it as a rough estimate.")


if __name__ == "__main__":
    main()