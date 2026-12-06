"""モーター指数と選手の調子指数(12/6夜)。
考え方: 「選手の強さだけで予想した着順率」と「実際」の差(残差)を使う。
  - 選手だけモデル: 展示前の特徴量からモーター・ボートの数字を抜いて、1着率・3着内率を予想
  - モーター指数: そのモーター(場×番号×モーターの期)の、前日までの残差の平均(件数が少ないと0に寄せる)
      → A級ばかり乗っていたから勝率が高い、という分を取り除いた「モーターだけの成績」
  - 調子指数: 選手の直近30走の (実際 − 選手だけの予想 − そのときのモーター指数) の平均
      → 選手の成績からモーターの分を外した、最近の調子
リーク対策: 選手だけモデルは「2025年で学習 → 2022〜24年の残差」「2023〜24年で学習 → 2025〜26年の残差」。
  テスト(2026)の特徴量は2026を学習に使っていないモデルから作る。指数はどれも前日までの残差だけで作る。
出力: data/motor_feat.parquet(学習用)、snap/motor_index.json(予測用: 最新のモーター指数・調子指数)
"""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from features import PRE, KEY, MI

MOTOR_COLS = {"motor_2r", "boat_2r"} | {f"{c}_{s}" for c in ("motor_2r", "boat_2r") for s in ("rk", "dev")}
RFEATS = [c for c in PRE if c not in MOTOR_COLS and c not in MI]
K_M, K_F, NF = 15.0, 10.0, 30   # 0に寄せる強さ(モーター・調子)、調子を見る走数

def motor_period(f):
    """モーターの期: 場の平均モーター2連率がほぼ0の日(新モーター)で期が変わる"""
    d = f.groupby(["jcd", "date"])["motor_2r"].mean().reset_index().sort_values(["jcd", "date"])
    z = d["motor_2r"] < 5
    d["mp"] = (z & ~z.groupby(d["jcd"]).shift(1, fill_value=False)).groupby(d["jcd"]).cumsum()
    return f.merge(d[["jcd", "date", "mp"]], on=["jcd", "date"], how="left")

def racer_only(f):
    P = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=2)
    f["e_win"] = np.nan; f["e_top3"] = np.nan
    plan = [([2025], [2022, 2023, 2024]), ([2023, 2024], [2025, 2026])]
    models = {}
    for tr_y, pr_y in plan:
        tr = f[f.year.isin(tr_y) & f.finish.notna()]
        for tg in ("win", "top3"):
            m = lgb.train(P, lgb.Dataset(tr[RFEATS], tr[tg], categorical_feature=["jcd"]), 400)
            idx = f.year.isin(pr_y)
            f.loc[idx, "e_" + tg] = m.predict(f.loc[idx, RFEATS])
            models[(tuple(tr_y), tg)] = m
    # レース内で合計を合わせる(1着は1、3着内は3)
    f["e_win"] = f["e_win"] / f.groupby(KEY)["e_win"].transform("sum")
    f["e_top3"] = 3 * f["e_top3"] / f.groupby(KEY)["e_top3"].transform("sum")
    return f, models

def prior_mean(f, keys, col, k):
    """keys単位で前日までの col の合計・件数 → (合計/(件数+k), 件数)"""
    d = f.dropna(subset=[col]).groupby(keys + ["date"])[col].agg(["sum", "count"]).reset_index().sort_values("date")
    g = d.groupby(keys)
    d["s"] = g["sum"].cumsum() - d["sum"]; d["n"] = g["count"].cumsum() - d["count"]
    return d[keys + ["date", "s", "n"]]

def build(f):
    f = motor_period(f)
    f, models = racer_only(f)
    f["rs_win"] = f["win"] - f["e_win"]; f["rs_top3"] = f["top3"] - f["e_top3"]
    f.loc[f.finish.isna(), ["rs_win", "rs_top3"]] = np.nan
    out = f[KEY + ["boat"]].copy()
    for c in ("win", "top3"):
        p = prior_mean(f, ["jcd", "motor", "mp"], "rs_" + c, K_M)
        x = f[KEY + ["boat", "motor", "mp"]].merge(p, on=["jcd", "motor", "mp", "date"], how="left")
        out["mi_" + c] = (x["s"] / (x["n"] + K_M)).fillna(0).values
        if c == "top3": out["mi_n"] = x["n"].fillna(0).values
    # 調子: 1走ごとに (残差 − そのときのモーター指数)。直近30走(前日まで)の平均
    f = f.merge(out[KEY + ["boat", "mi_win", "mi_top3"]], on=KEY + ["boat"], how="left")
    f = f.sort_values(["toban", "date", "rno"])
    for c in ("win", "top3"):
        f["nf_" + c] = f["rs_" + c] - f["mi_" + c]
        g = f.groupby("toban")["nf_" + c]
        # 前日までに限るため、同じ日の走りは含めない: 日単位で集計してから直近
        d = f.dropna(subset=["nf_" + c]).groupby(["toban", "date"])["nf_" + c].agg(["sum", "count"]).reset_index()
        d = d.sort_values(["toban", "date"]); gg = d.groupby("toban")
        # 直近およそ30走 ≒ 直近10日分の開催日(1日2走前後)。日単位のローリングで近似
        d["s"] = gg["sum"].transform(lambda s: s.shift(1).rolling(12, min_periods=1).sum())
        d["n"] = gg["count"].transform(lambda s: s.shift(1).rolling(12, min_periods=1).sum())
        x = f[KEY + ["boat", "toban"]].merge(d[["toban", "date", "s", "n"]], on=["toban", "date"], how="left")
        f["fi_" + c] = (x["s"] / (x["n"] + K_F)).fillna(0).values
        if c == "top3": f["fi_n"] = x["n"].fillna(0).values
    out = out.merge(f[KEY + ["boat", "fi_win", "fi_top3", "fi_n"]], on=KEY + ["boat"], how="left")
    for c in ("mi_top3", "fi_top3"):
        g = out.groupby(KEY)[c]; out[c + "_rk"] = g.rank(ascending=False, method="min"); out[c + "_dev"] = out[c] - g.transform("mean")
    return out, f, models

def main():
    f = pd.read_parquet("data/feat.parquet")
    f = f.drop(columns=[c for c in MI if c in f.columns])
    f = f[f["finish"].notna() | f["fin_raw"].notna()].copy()
    f["year"] = f["date"].astype(str).str[:4].astype(int); f["jcd"] = f["jcd"].astype("category")
    out, ff, models = build(f)
    out.to_parquet("data/motor_feat.parquet", index=False)
    full = pd.read_parquet("data/feat.parquet"); full = full.drop(columns=[c for c in MI if c in full.columns])
    full.merge(out, on=KEY + ["boat"], how="left").to_parquet("data/feat.parquet", index=False)   # 学習用の表にも入れる
    # 予測用スナップショット: 最新日までの残差で、モーター(場×番号, 最新の期)と選手の指数
    ff["jcd_i"] = ff["jcd"].astype(int)
    last = ff[ff.mp == ff.groupby("jcd_i")["mp"].transform("max")]
    M = {}
    for (j, mt), g in last.dropna(subset=["rs_top3"]).groupby(["jcd_i", "motor"]):
        n = len(g); M.setdefault(str(j), {})[str(int(mt))] = [round(g.rs_top3.sum() / (n + K_M), 4), round(g.rs_win.sum() / (n + K_M), 4), n]
    R = {}
    for t, g in ff.dropna(subset=["nf_top3"]).groupby("toban"):
        days = sorted(g.date.unique())[-12:]; h = g[g.date.isin(days)]; n = len(h)
        R[str(int(t))] = [round(h.nf_top3.sum() / (n + K_F), 4), round(h.nf_win.sum() / (n + K_F), 4), n]
    os.makedirs("snap", exist_ok=True)
    json.dump(dict(asof=str(ff.date.max()), motor=M, racer=R), open("snap/motor_index.json", "w"), separators=(",", ":"))
    for (ty, tg), m in models.items():
        if ty == (2023, 2024): m.save_model(f"models/racer_only_{tg}.txt")
    print("motor_feat", out.shape, "snap", len(M), "場", len(R), "選手")
    print(out.describe().T.round(3).to_string())

if __name__ == "__main__":
    main()
