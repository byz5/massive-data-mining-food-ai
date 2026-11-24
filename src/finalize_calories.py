import pandas as pd
df = pd.read_csv("data/calories.csv")
assert df.cal_per_100g.notna().all(), df[df.cal_per_100g.isna()].food.tolist()
df["cal_low"] = 0.7 * df.cal_per_100g
df["cal_high"] = 1.5 * df.cal_per_100g
df["cal_mid"] = (df.cal_low + df.cal_high) / 2
df.to_csv("data/calories_final.csv", index=False)
print(df[["food", "cal_per_100g", "cal_mid"]].describe())