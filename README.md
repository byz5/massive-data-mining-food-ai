# CS 550 Final Project - Calories from Food Photos + Text

Group 2: Brian Zhao, Anna Lu, Benjamin Huang

This repo has the code for our final project. We use CLIP features from Food-101 photos to test whether adding a short text description helps a model guess the food (and its calories) better than the photo alone. All the details and results are in our report in the `report/` folder.

## Setup

We used Python 3.11. No GPU is needed; everything runs on a regular laptop CPU (it will also use an Apple or NVIDIA GPU if you have one). Food-101 needs about 5 GB of space.

```bash
pip install torch torchvision transformers pandas numpy scikit-learn scipy matplotlib requests tqdm Pillow
```

Run all commands from the main repo folder, because the scripts use relative paths.

## Data

Food-101 is too big for GitHub, so the first script downloads it into `data/` for you. Our calorie table is already in the repo at `data/calories.csv`. We made it by hand with kcal per 100 g and a guessed serving size for each food.

## Running everything

```bash
python src/prepare_data.py          # download Food-101 + make the train/val split
python src/finalize_calories.py     # make calorie ranges -> data/calories_final.csv
python src/extract_features.py      # get CLIP features (slowest step, ~30-60 min, resumes if stopped)
python src/make_text.py             # make text A, B and C
python src/zero_shot.py             # zero-shot CLIP baselines
python src/train.py 0 1 2           # train all models with seeds 0, 1 and 2 (a few minutes)
python src/analyze.py               # summary table, top 10 foods, bar chart
```

Everything gets saved in the `results/` folder:
- `zero_shot.csv`: zero-shot results
- `results.csv`: every model, text type and seed
- `summary.csv`: mean and std for each model
- `top10_improved.csv` / `top10_worsened.csv`: foods that text B helped or hurt the most
- `top1.png`: bar chart of accuracy
- `preds/`: saved test predictions for every model and seed


## Quick test

To check that everything runs before doing the full thing, set `SMOKE=1`. It only uses a few images and saves to `data/features_smoke/`, so it won't touch the real files. Ignore the numbers it gives.

Windows PowerShell (what we used):
```powershell
$env:SMOKE="1"
python src\extract_features.py; python src\make_text.py; python src\zero_shot.py; python src\train.py 0; python src\analyze.py
Remove-Item Env:SMOKE
```

Mac/Linux:
```bash
export SMOKE=1
python src/extract_features.py && python src/make_text.py && python src/zero_shot.py && python src/train.py 0 && python src/analyze.py
unset SMOKE
```

## Calorie demo

You can also try it on your own picture. The demo uses zero-shot CLIP (it compares the photo to all 101 food names), not the models we trained.

```bash
python src/estimate_calories.py path/to/image.jpg
python src/estimate_calories.py path/to/image.jpg --top-k 5
```

For example, on a hamburger photo saved as `images/test1.png`:

```bash
python src/estimate_calories.py images/test1.png
```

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

Some notes on the output:
- The percentages are relative scores across the 101 foods, so 80.3% doesn't mean the model is 80.3% sure.
- The calories are only for the top guess: 264 kcal per 100 g x 200 g / 100 = 528 kcal. The 200 g is our guessed serving size from `data/calories_final.csv`, not something measured from the photo.
- `mps` means it ran on an Apple GPU. You'll see `cuda` on an NVIDIA GPU or `cpu` otherwise. The first run is slower because it downloads CLIP.
- You might also see some harmless warnings from PyTorch or Hugging Face (like a message about `HF_TOKEN`). They don't change the result.