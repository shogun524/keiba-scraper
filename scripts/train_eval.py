"""展示前AI / 展示後AI を作って年別に検証。
学習: 2023-2024(2022は選手成績の助走期間) / 早期終了: 2025 / テスト: 2026
"""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from features import PRE, POST_T, POST_O, KEY

def norm(df, col):
    return df[col] / df.groupby(KEY)[col].transform("sum")

def evaluate(df, pcol):
    d = df.dropna(subset=["finish"]).copy()
    d["p"] = norm(d, pcol)
    w = d[d["win"] == 1]
    ll = -np.log(w["p"].clip(1e-6)).mean()
    top = d.loc[d.groupby(KEY)["p"].idxmax()]
    hit = top["win"].mean()
    # 予測1位の1着率が高い順に: 確率帯ごとの実際の勝率(較正)
    bins = pd.cut(d["p"], [0, .1, .2, .3, .4, .5, .6, .7, .8, 1.0])
    cal = d.groupby(bins, observed=True).agg(n=("win", "size"), pred=("p", "mean"), act=("win", "mean")).round(3)
    return dict(races=int(len(top)), logloss=round(ll, 4), top_hit=round(hit, 4)), cal

def fit(tr, va, feats, target):
    P = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=2)
    dt = lgb.Dataset(tr[feats], tr[target], categorical_feature=["jcd"] if "jcd" in feats else "auto")
    dv = lgb.Dataset(va[feats], va[target], reference=dt)
    m = lgb.train(P, dt, 3000, valid_sets=[dv], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m

def main():
    f = pd.read_parquet("data/feat.parquet")
    from slit import add_slit; f = add_slit(f)   # 12/7: スリットアラート
    f = f[f["finish"].notna() | f["fin_raw"].notna()]
    f["year"] = f["date"].astype(str).str[:4].astype(int)
    f["jcd"] = f["jcd"].astype("category")
    tr, va, te = f[f.year.isin([2023, 2024])], f[f.year == 2025], f[f.year == 2026]
    out = {}
    # ベースライン: 場×枠の勝率だけ
    te = te.copy(); te["p_base"] = te["jb_win"].fillna(1/6)
    out["base"], _ = evaluate(te, "p_base")
    models = {}
    for name, feats in [("pre", PRE), ("post", PRE + POST_T)]:
        for tg in ["win", "top2", "top3"]:
            m = fit(tr, va, feats, tg); models[(name, tg)] = m
            te[f"p_{name}_{tg}"] = m.predict(te[feats], num_iteration=m.best_iteration)
        out[name], cal = evaluate(te, f"p_{name}_win")
        imp = pd.Series(models[(name, "win")].feature_importance("gain"), index=feats).sort_values(ascending=False)
        out[name]["top_features"] = (imp / imp.sum()).head(12).round(3).to_dict()
        print(name, out[name]); print(cal)
        os.makedirs("models", exist_ok=True)
        for tg in ["win", "top2", "top3"]:
            models[(name, tg)].save_model(f"models/{name}_{tg}.txt", num_iteration=models[(name, tg)].best_iteration)
    print("base", out["base"])
    json.dump(out, open("models/eval.json", "w"), ensure_ascii=False, indent=1, default=float)
    te[KEY + ["boat", "finish", "win", "top2", "top3"] + [c for c in te.columns if c.startswith("p_")]].to_parquet("data/test_pred.parquet", index=False)

if __name__ == "__main__":
    main()
