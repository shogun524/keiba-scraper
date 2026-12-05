"""予測日に使う「前日までの選手・場の成績」の最新値だけを小さな表にする → snap/*.csv(gitに入れる)"""
import os, sys, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from features import base_table

SPECS = [("r", ["toban"], ["win", "top2", "top3", "st_v", "st_f"]), ("rb", ["toban", "boat"], ["win", "top2", "top3"]),
         ("rj", ["toban", "jcd"], ["win", "top3"]), ("jb", ["jcd", "boat"], ["win", "top2", "top3"])]

def main():
    p = pd.read_csv("data/program.csv", low_memory=False); r = pd.read_csv("data/result.csv", low_memory=False)
    h = base_table(p, r).dropna(subset=["finish"]); h["st_v"] = h["st"].where(h["st_f"] == 0)
    os.makedirs("snap", exist_ok=True)
    for name, keys, cols in SPECS:
        g = h.groupby(keys)[cols].agg(["mean", "count"])
        out = pd.DataFrame({f"{name}_{c}": g[(c, "mean")] for c in cols})
        out[f"{name}_n"] = g[(cols[0], "count")]
        out.round(4).reset_index().to_csv(f"snap/{name}.csv", index=False)
    open("snap/asof.txt", "w").write(str(h["date"].max()))
    import racer_stats; racer_stats.main()
    print("asof", h["date"].max(), {n: len(pd.read_csv(f"snap/{n}.csv")) for n, _, _ in SPECS})

if __name__ == "__main__":
    main()
