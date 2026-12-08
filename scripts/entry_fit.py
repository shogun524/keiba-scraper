"""進入を入れ直したときの補正(12/9)。scripts/entry_eval.py の結果(data/entry_eval.parquet)を使う。
補正のしかた: 1着率 × (場の新しいコースの1着率 ÷ 元のコースの1着率)^a、2連対・3連対は対数オッズで同じように足す。そのあとレース内で合計1・2・3に。
元のコース: 展示後AIはスタート展示の進入、展示前AIは枠。係数 a は2026年(学習に使っていない年)の「展示と本番で進入が違ったレース」で決める。
確認(2026年前半で決め後半で): 展示後 1着率の外れ具合 1.2563→1.2200(AIを計算し直すと1.2233)、展示前 1.2733→1.2520。
出力 snap/course_rate.json: {"rate": {場: [[1着率,2連対率,3連対率] × コース1〜6]}, "a": {"pre": [..3], "post": [..3]}}
"""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb
from scipy.optimize import minimize_scalar
sys.path.insert(0, os.path.dirname(__file__))
from features import PRE, KEY as K

TG = ["win", "top2", "top3"]; VC = {"win": "w", "top2": "t2", "top3": "t3"}; KK = {"win": 1, "top2": 2, "top3": 3}


def rates(f):
    h = f[f.course.notna() & f.finish.notna()].copy()
    h["w"] = (h.finish == 1) * 1.; h["t2"] = (h.finish <= 2) * 1.; h["t3"] = (h.finish <= 3) * 1.
    return h.groupby([h.jcd.astype(int), h.course.astype(int)])[["w", "t2", "t3"]].mean()


def adj(d, col, tg, a, V, oc, nc):
    o = V[VC[tg]].reindex(list(zip(d.jcd_c, oc))).values; n = V[VC[tg]].reindex(list(zip(d.jcd_c, nc))).values
    if tg == "win":
        w = d[col] * (n / o) ** a; return w / w.groupby([d[x] for x in K]).transform("sum")
    lo = np.log(d[col] / (1 - d[col]).clip(1e-6)) + a * (np.log(n / (1 - n)) - np.log(o / (1 - o)))
    p = 1 / (1 + np.exp(-lo)); return p / p.groupby([d[x] for x in K]).transform("sum") * KK[tg]


def L(p, d, tg):
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6); y = d[tg].values
    return -np.log(p[y == 1]).mean() if tg == "win" else -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()


def fit(d, col, tg, V, oc, nc):
    return minimize_scalar(lambda a: L(adj(d, col, tg, a, V, oc, nc), d, tg), bounds=(0, 2), method="bounded").x


def main():
    f = pd.read_parquet("data/feat.parquet")
    V0 = rates(f[(f.date >= 20240101) & (f.date < 20260101)])
    out = {"a": {"pre": [], "post": []}}
    R = pd.read_parquet("data/entry_eval.parquet"); s = R[R.chg]
    for tg in TG:
        a = fit(s, "q_" + tg, tg, V0, s.ex_course.astype(int), s.course.astype(int)); out["a"]["post"].append(round(float(a), 3))
    t = f[(f.date >= 20260101) & f.finish.notna()].copy()
    ok = t.groupby(K).course.transform(lambda x: x.notna().all() and len(x) == 6 and set(x.astype(int)) == set(range(1, 7)))
    t = t[ok.astype(bool)].copy(); t["jcd_c"] = t.jcd.astype(int)
    t["jcd"] = pd.Categorical(t.jcd_c, categories=sorted(pd.read_csv("snap/jb.csv").jcd.unique()))
    for tg in TG: t["p_" + tg] = lgb.Booster(model_file=f"models/pre_{tg}.txt").predict(t[PRE])
    t["p_win"] = t.p_win ** 1.03
    for tg in TG: t["p_" + tg] = t["p_" + tg] / t.groupby(K)["p_" + tg].transform("sum") * KK[tg]
    t["win"] = (t.finish == 1) * 1; t["top2"] = (t.finish <= 2) * 1; t["top3"] = (t.finish <= 3) * 1
    t = t[t.groupby(K)["course"].transform(lambda x: bool((x != t.loc[x.index, "boat"]).any())).astype(bool)]
    for tg in TG:
        a = fit(t, "p_" + tg, tg, V0, t.boat.astype(int), t.course.astype(int)); out["a"]["pre"].append(round(float(a), 3))
    V = rates(f[f.date >= 20240101])   # 本番用の率は2024年〜直近
    out["rate"] = {str(j): [[round(float(V.loc[(j, c), k]), 4) if (j, c) in V.index else None for k in ("w", "t2", "t3")] for c in range(1, 7)] for j in sorted(V.index.get_level_values(0).unique())}
    json.dump(out, open("snap/course_rate.json", "w"), ensure_ascii=False)
    print(out["a"])


if __name__ == "__main__":
    main()
