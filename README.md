# Massive Data Mining Project: Food Calorie Estimator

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

### Example

Run the script on a photo (here, a hamburger saved as `images/test1.png`):

```bash
python src/estimate_calories.py images/test1.png
```

Output:

```text
Loading CLIP on mps; the model downloads the first time it runs...

Likely foods (CLIP scores are relative, not calibrated probabilities):
1. hamburger — 80.3% relative score
2. poutine — 4.6% relative score
3. french fries — 3.8% relative score

Estimated calories: about 528 kcal
Based on the table's assumed serving of 200 g (264 kcal per 100 g).
This does not measure the actual portion size; treat it as a rough estimate.
```

How to read it:

- **Likely foods:** the top 3 Food-101 classes by CLIP similarity (use `--top-k 5` for more). The percentages are
  relative scores across the 101 classes, not calibrated probabilities, so 80.3% does not mean "80.3% sure".
- **Estimated calories:** computed for the top-1 class only: 264 kcal per 100 g × 200 g assumed serving / 100 = 528 kcal.
  The serving size is a fixed value from `data/calories_final.csv`; it is not measured from the photo.
- **Device line:** `Loading CLIP on mps` means Apple GPU acceleration. You will see `cuda` on an NVIDIA GPU or `cpu` otherwise.
  The first run downloads the CLIP model, so it is slower.
- On first run you may also see harmless messages from PyTorch (the macOS redirects note) and Hugging Face (a request to set
  `HF_TOKEN`). They do not affect the result.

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
