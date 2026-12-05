"""data/*.csv → data/feat.parquet(全期間の特徴量つき表)"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from features import base_table, pre_features, post_features, KEY

def main():
    p = pd.read_csv("data/program.csv", low_memory=False); r = pd.read_csv("data/result.csv", low_memory=False)
    b = base_table(p, r); del p, r
    if os.path.exists("data/bc.csv"):
        bc = pd.read_csv("data/bc.csv")
        b = b.merge(bc, on=KEY + ["boat"], how="left")
    f = pre_features(b, b); del b
    f = post_features(f)
    for c in f.columns:
        if f[c].dtype == "float64": f[c] = f[c].astype("float32")
    f.to_parquet("data/feat.parquet", index=False); print(f.shape)

if __name__ == "__main__":
    main()
