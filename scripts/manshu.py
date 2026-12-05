"""万舟率(3連単10000円以上の確率)と、3連単配当の中央値をレースごとに予測する。
材料: 展示前AIの1着率(1号艇・最大・ばらつき)、3連単の最有力目の確率、場、レース種別
学習 2023-2024 → 確認 2025・2026。models/manshu_*.txt に保存"""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from features import PRE, KEY

def race_feats(df, pcol):
    g = df.groupby(KEY)
    out = pd.DataFrame({
        "p1": g.apply(lambda x: x.loc[x.boat == 1, pcol].sum(), include_groups=False),
        "pmax": g[pcol].max(), "ent": g[pcol].apply(lambda p: -(p * np.log(p.clip(1e-6))).sum()),
        "p2nd": g[pcol].apply(lambda p: p.nlargest(2).iloc[-1]),
    })
    out["top3sum"] = g[pcol].apply(lambda p: p.nlargest(3).sum())
    first = g.first()
    for c in ["jcd", "rc_final", "rc_sel", "dist"]:
        out[c] = first[c]
    out["cls_mean"] = g["cls_n"].mean(); out["a1n"] = g["cls_n"].apply(lambda x: (x == 4).sum())
    return out.reset_index()

RF = ["p1", "pmax", "ent", "p2nd", "top3sum", "jcd", "rc_final", "rc_sel", "cls_mean", "a1n"]

def main():
    f = pd.read_parquet("data/feat.parquet", columns=list(set(PRE + KEY + ["finish", "cls_n", "dist"])))
    f = f[f.date.astype(str) >= "20230101"]
    f["jcd"] = f["jcd"].astype("category")
    m = lgb.Booster(model_file="models/pre_win.txt"); f["p"] = m.predict(f[PRE]); f["p"] = f["p"] / f.groupby(KEY)["p"].transform("sum")
    f["jcd"] = f["jcd"].astype(int)
    R = race_feats(f, "p")
    pay = pd.read_csv("data/payout.csv"); st = pay[pay.bet == "st"].groupby(KEY)["yen"].max().reset_index()
    R = R.merge(st, on=KEY, how="inner"); R["man"] = (R.yen >= 10000).astype(int); R["ly"] = np.log(R.yen)
    R["yr"] = R.date.astype(str).str[:4]
    tr = R[R.yr.isin(["2023", "2024"])]
    P = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, verbose=-1, num_threads=2)
    mc = lgb.train(dict(P, objective="binary"), lgb.Dataset(tr[RF], tr.man, categorical_feature=["jcd"]), 400)
    mq = lgb.train(dict(P, objective="quantile", alpha=0.5), lgb.Dataset(tr[RF], tr.ly, categorical_feature=["jcd"]), 400)
    for y in ["2025", "2026"]:
        te = R[R.yr == y].copy(); te["pm"] = mc.predict(te[RF]); te["q50"] = np.exp(mq.predict(te[RF]))
        b = pd.cut(te.pm, [0, .05, .1, .15, .2, .3, .4, 1])
        cal = te.groupby(b, observed=True).agg(n=("man", "size"), pred=("pm", "mean"), act=("man", "mean"), q50=("q50", "median"), real_med=("yen", "median"))
        print(y, "レース", len(te), "万舟の実際", round(te.man.mean(), 3), " 中央値の当たり(実際が予測以下の割合)", round((te.yen <= te.q50).mean(), 3)); print(cal.round(3).to_string())
    mc.save_model("models/manshu_cls.txt"); mq.save_model("models/manshu_q50.txt")

if __name__ == "__main__":
    main()
