"""万舟率(3連単10000円以上の確率)と、3連単配当の中央値をレースごとに予測する。
材料: 展示前AIの1着率(1号艇・最大・ばらつき)、3連単の最有力目の確率、場、レース種別
学習 2023-2024 → 確認 2025・2026。models/manshu_*.txt に保存"""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from features import PRE, KEY

def race_feats(df, pcol):
    d = df[KEY + ["boat", pcol, "rc_final", "rc_sel", "dist", "cls_n"]].copy()
    d["_p"] = d[pcol].clip(1e-6, 1)
    d["_ent"] = -d["_p"] * np.log(d["_p"])
    d["_p1"] = np.where(d["boat"] == 1, d["_p"], 0.0)
    d["_rk"] = d.groupby(KEY)["_p"].rank(ascending=False, method="first")
    d["_p2"] = np.where(d["_rk"] == 2, d["_p"], 0.0); d["_t3"] = np.where(d["_rk"] <= 3, d["_p"], 0.0)
    d["_a1"] = (d["cls_n"] == 4).astype(int)
    out = d.groupby(KEY).agg(p1=("_p1", "sum"), pmax=("_p", "max"), ent=("_ent", "sum"), p2nd=("_p2", "sum"), top3sum=("_t3", "sum"),
                             rc_final=("rc_final", "first"), rc_sel=("rc_sel", "first"), dist=("dist", "first"),
                             cls_mean=("cls_n", "mean"), a1n=("_a1", "sum")).reset_index()
    return out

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
    # 高いところで出しすぎるので、2025年で較正(予測→実際の対応表)して2026年で確かめる
    from sklearn.isotonic import IsotonicRegression
    c25 = R[R.yr == "2025"]; iso = IsotonicRegression(out_of_bounds="clip", y_min=0.02, y_max=0.6).fit(mc.predict(c25[RF]), c25.man)
    xs = np.linspace(0, 0.7, 71); json.dump({"x": xs.round(3).tolist(), "y": iso.predict(xs).round(4).tolist()}, open("models/manshu_cal.json", "w"))
    for y in ["2025", "2026"]:
        te = R[R.yr == y].copy(); te["pm"] = np.interp(mc.predict(te[RF]), xs, iso.predict(xs)); te["q50"] = np.exp(mq.predict(te[RF]))
        b = pd.cut(te.pm, [0, .05, .1, .15, .2, .3, .4, 1])
        cal = te.groupby(b, observed=True).agg(n=("man", "size"), pred=("pm", "mean"), act=("man", "mean"), q50=("q50", "median"), real_med=("yen", "median"))
        print(y, "レース", len(te), "万舟の実際", round(te.man.mean(), 3), " 中央値の当たり(実際が予測以下の割合)", round((te.yen <= te.q50).mean(), 3)); print(cal.round(3).to_string())
    mc.save_model("models/manshu_cls.txt"); mq.save_model("models/manshu_q50.txt")

if __name__ == "__main__":
    main()
