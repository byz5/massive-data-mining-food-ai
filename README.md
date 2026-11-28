# Massive Data Mining Food AI

This project identifies food in photos using CLIP and estimates calories using a table of 101 Food-101 categories. It also compares:

- A trained photo-only classification model
- Zero-shot classification using class names
- Zero-shot classification using food descriptions
- Estimated calories based on assumed serving sizes

## Requirements

- Python 3.11 or newer
- Approximately 5 GB of storage for Food-101
- Python packages:

```bash
pip install torch torchvision transformers pandas scikit-learn requests tqdm Pillow numpy
```

## How It Works

1. `prepare_data.py` downloads the Food-101 dataset and creates a training/validation split.
2. `extract_features.py` converts Food-101 images into CLIP features.
3. `make_text.py` creates text descriptions for zero-shot food classification.
4. `photo_only.py` trains a neural network to classify foods from image features.
5. `zero_shot.py` compares image features with class names or descriptions.
6. `estimate_calories.py` identifies a food in a photo and calculates estimated calories from `data/calories_final.csv`.

The calorie estimate uses:

```text
calories per 100 g × assumed portion grams / 100
```

This is only an estimate and does not measure the actual portion in the photo.

## Setup

Run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision transformers pandas scikit-learn requests tqdm Pillow numpy
```

## Download the Dataset

```bash
python src/prepare_data.py
```

This downloads Food-101 into `data/` and creates:

```text
data/splits/split.json
```

## Run the Full Project

```bash
python src/extract_features.py
python src/make_text.py
python src/zero_shot.py
python src/photo_only.py
```

The project creates feature files in `data/features/` and results in `data/results/`.

## Estimate Calories for an Image

```bash
python src/estimate_calories.py path/to/image.jpg
```

Show more food matches:

```bash
python src/estimate_calories.py path/to/image.jpg --top-k 5
```

Example:

```text
Likely foods:
1. apple pie
2. carrot cake
3. cheesecake

Estimated calories: about 296 kcal
```

## Calorie Table

The project uses:

- `data/calories.csv`: calorie and portion data
- `data/calories_final.csv`: final calorie values and estimated ranges

To rebuild the calorie range file:

```bash
python src/finalize_calories.py
```

## Smoke Test

A smoke test processes fewer images:

```bash
SMOKE=1 python src/extract_features.py
SMOKE=1 python src/make_text.py
SMOKE=1 python src/zero_shot.py
SMOKE=1 python src/photo_only.py
```

## Notes

- The calorie estimate does not account for unknown ingredients or actual serving size.
- Food-101 provides category labels, not calorie ground truth.