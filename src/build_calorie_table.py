import os, time, requests, pandas as pd
from pathlib import Path
from torchvision.datasets import Food101

out = Path("data/calories.csv")
assert not out.exists(), "calories.csv exists; delete it only if you want to start over"
key = os.environ["USDA_KEY"]
rows = []
for name in Food101("data", split="test").classes:
    r = requests.get("https://api.nal.usda.gov/fdc/v1/foods/search", timeout=30, params={
        "api_key": key, "query": name.replace("_", " "),
        "dataType": "Foundation,SR Legacy", "pageSize": 1})
    desc = fid = kcal = None
    foods = r.json().get("foods", []) if r.ok else []
    if foods:
        f = foods[0]; desc, fid = f["description"], f["fdcId"]
        for n in f["foodNutrients"]:
            if n.get("nutrientName", "").startswith("Energy") and n.get("unitName") == "KCAL":
                kcal = n["value"]; break
    rows.append(dict(food=name, usda_match=desc, fdc_id=fid, cal_per_100g=kcal,
                     assumed_portion_g="", notes=""))
    time.sleep(0.4)
pd.DataFrame(rows).to_csv(out, index=False)