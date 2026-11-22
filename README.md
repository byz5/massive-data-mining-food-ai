# massive-data-mining-food-ai

Food image analysis project for exploring food categories and, once the required model and nutrition data are integrated, calorie estimates.

## Setup

Use Python 3.11 or newer (tested on Python 3.13). Run these commands from the repository root.

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision transformers pandas scikit-learn requests matplotlib seaborn tqdm Pillow numpy
```

### 3. Download and prepare Food-101

```bash
python src/prepare_data.py
```

This downloads the Food-101 dataset (approximately 5 GB) under `data/` and writes the deterministic training/validation indices to `data/splits/split.json`. Keep the working directory at the repository root when running the script because its data paths are relative to that directory.

## Calorie analysis status

The calorie-analysis model cannot be started yet: this repository does not currently include model code or a calorie-analysis dataset integration. Food-101 supplies food-category labels, not calorie or portion-size ground truth. The calorie dataset must be integrated with a model before a valid calorie-analysis launch command can be documented.
