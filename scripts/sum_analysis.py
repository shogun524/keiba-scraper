"""sum理論の分析。
1) 場ごと: 展示・一周(半周×2)・まわり足・直線の「6艇平均との差」が1着/2-3着にどれだけ効くか
   (枠と選手の強さを揃えたロジスティック回帰)。効く分だけ重みにして data/sum_weights.json に保存
2) 選手ごと: sum理論でレース内1位(または上位2)のときの1着率の上がり方を、全体平均へ寄せて(縮小推定)保存
   → data/racer_sum.csv
学習に使う期間だけで作る(引数 end: この日付より前)
"""
import sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

K = ["date", "jcd", "rno"]
COMP = {"tenji": "tenji", "lap": "lapx", "turn": "ori_turn", "str": "ori_str"}

def prep(f):
    d = f.copy()
    d["lapx"] = d["ori_lap"].fillna(d["ori_half"] * 2 if "ori_half" in d else np.nan)
    for k, c in COMP.items():
        d[k + "_d"] = d[c] - d.groupby(K)[c].transform("mean")
    return d

def venue_weights(d, target="win"):
    W, R = {}, []
    for j, g in d.groupby("jcd"):
        cols = [k for k in COMP if g[k + "_d"].notna().mean() > 0.8]
        g = g.dropna(subset=[k + "_d" for k in cols] + ["nat_win_dev"])
        if len(g) < 3000 or not cols: continue
        X = pd.concat([g[[k + "_d" for k in cols]], g[["nat_win_dev", "rb_win_dev"]].fillna(0), pd.get_dummies(g["boat"], prefix="b", drop_first=True)], axis=1).astype(float)
        sd = X[[k + "_d" for k in cols]].std()
        Xs = X.copy(); Xs[[k + "_d" for k in cols]] = X[[k + "_d" for k in cols]] / sd
        row = {"jcd": int(j), "n": int(len(g)) // 6}
        for tg in ["win", "top23"]:
            y = g["win"] if tg == "win" else g["finish"].isin([2, 3]).astype(int)
            m = LogisticRegression(max_iter=500, C=1.0).fit(Xs, y)
            for i, k in enumerate(cols):
                row[f"{tg}_{k}"] = round(float(m.coef_[0][i]), 3)   # 1標準偏差 速い(小さい)ほどマイナス=効く
        # 重み(1秒あたり): 1着への効き(マイナスのみ)を標準偏差で割る → 合計1に
        w = {k: max(0.0, -row[f"win_{k}"]) / sd[k + "_d"] for k in cols}
        s = sum(w.values()) or 1
        W[int(j)] = {k: round(v / s, 4) for k, v in w.items()}
        row.update({f"w_{k}": W[int(j)][k] for k in cols}); R.append(row)
    return W, pd.DataFrame(R)

def racer_lift(d, prior_n=30):
    d = d.dropna(subset=["sum_w"]).copy()
    d["s_rk"] = d.groupby(K)["sum_w"].rank(method="min")
    base = d.groupby("s_rk")["win"].mean()   # 全体: 順位ごとの1着率
    d["exp"] = d["s_rk"].map(base)
    g = d.groupby("toban").agg(n=("win", "size"), act=("win", "sum"), exp=("exp", "sum"))
    top = d[d["s_rk"] <= 2].groupby("toban").agg(n_top=("win", "size"), act_top=("win", "sum"), exp_top=("exp", "sum"))
    g = g.join(top, how="left").fillna(0)
    # 縮小推定: (実績+prior)/(期待+prior)。1より大きいほど「sum理論の上位でよく勝つ」選手
    g["lift"] = (g["act"] + prior_n * 0.18) / (g["exp"] + prior_n * 0.18)
    g["lift_top"] = (g["act_top"] + prior_n * 0.3) / (g["exp_top"] + prior_n * 0.3)
    return g.reset_index()

if __name__ == "__main__":
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from features import sum_theory
    end = sys.argv[1] if len(sys.argv) > 1 else "20260101"
    f = pd.read_parquet("data/feat.parquet")
    f = f[(f["date"].astype(str) < end) & f["finish"].notna() & (f["ori_lap"].notna() | f["ori_str"].notna())]
    d = prep(f)
    W, R = venue_weights(d)
    json.dump(W, open("data/sum_weights.json", "w"), indent=1)
    print(R.to_string())
    d = sum_theory(d, W)
    lift = racer_lift(d)
    lift.to_csv("data/racer_sum.csv", index=False)
    print(lift.sort_values("lift_top", ascending=False).head(10).to_string())
