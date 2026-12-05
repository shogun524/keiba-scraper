"""sum理論の効き方を、展示前AIの確率を土台にして測る(=展示前AIで分かっている分を除いた、sumだけの上乗せ)。
場ごと: 0.1秒速いと1着率が何倍か(オッズ比)、2-3着も。値の帯ごとの「実際の1着率÷展示前AIの1着率」
選手ごと: 同じく選手ごとの上乗せ(少ない出走は全体へ寄せる)→ data/racer_sum.csv(展示後AIの特徴量に使う)
引数: 期間の終わり(この日付より前だけ使う)"""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(__file__))
from features import PRE, KEY, sum_theory
from sum_analysis import NAME

def main(end):
    pick = {int(k): v for k, v in json.load(open("data/sum_pick.json")).items()}
    f = pd.read_parquet("data/feat.parquet")
    f = f[(f["date"].astype(str) < end) & f["finish"].notna() & f["tenji"].notna()].copy()
    f = sum_theory(f, pick).dropna(subset=["sum_dev"])
    f["jcd"] = f["jcd"].astype("category")
    m = lgb.Booster(model_file="models/pre_win.txt"); f["pre"] = m.predict(f[PRE]); f["pre"] = f["pre"] / f.groupby(KEY)["pre"].transform("sum")
    f["jcd"] = f["jcd"].astype(int)
    f["val"] = -f["sum_dev"]                     # 平均−自分(プラス=速い)
    f["lp"] = np.log(f["pre"].clip(1e-4, 1 - 1e-4) / (1 - f["pre"].clip(1e-4, 1 - 1e-4)))
    f["t23"] = f["finish"].isin([2, 3]).astype(int)
    bins = [-9, -0.3, -0.1, 0.1, 0.3, 0.6, 9]; lab = ["-0.3以下", "-0.3〜-0.1", "±0.1", "+0.1〜+0.3", "+0.3〜+0.6", "+0.6以上"]
    f["b"] = pd.cut(f["val"], bins, labels=lab)
    rows = []
    def eff(g, y):
        X = g[["lp", "val"]].to_numpy()
        lr = LogisticRegression(C=10, max_iter=300).fit(X, g[y]); return float(np.exp(lr.coef_[0][1] * 0.1))
    for j, g in list(f.groupby("jcd")) + [(0, f)]:
        r = {"場": NAME.get(int(j), "全場"), "レース": g.groupby(KEY).ngroups, "使うタイム": ("直線" if pick.get(int(j)) == "str" else "まわり足") if j else "",
             "0.1秒で1着(倍)": round(eff(g, "win"), 3), "0.1秒で2-3着(倍)": round(eff(g, "t23"), 3)}
        for b, x in g.groupby("b", observed=True):
            r[f"実際÷AI {b}"] = round(x["win"].sum() / x["pre"].sum(), 2) if len(x) >= 30 else None
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv("data/sum_effect_venue.csv", index=False); print(T.to_string(index=False))
    # 選手ごと: 実際の1着 − (展示前AI + 全体のsum効果)の残りを、sumの値の向きで割る簡易版ではなく、
    # 「sumがプラスのとき実際÷AI」と「マイナスのとき実際÷AI」の差(縮小推定)
    k = 3.0   # 期待勝ち数3回分を全体の値として足す
    allp = f[f.val > 0.1]; alln = f[f.val < -0.1]
    gp, gn = allp["win"].sum() / allp["pre"].sum(), alln["win"].sum() / alln["pre"].sum()
    a = f[f.val > 0.1].groupby("toban").agg(w_p=("win", "sum"), e_p=("pre", "sum"), n_p=("win", "size"))
    b = f[f.val < -0.1].groupby("toban").agg(w_n=("win", "sum"), e_n=("pre", "sum"), n_n=("win", "size"))
    R = a.join(b, how="outer").fillna(0)
    R["r_plus"] = (R.w_p + k * gp) / (R.e_p + k); R["r_minus"] = (R.w_n + k * gn) / (R.e_n + k)
    R["sum_sens"] = R.r_plus / R.r_minus           # 1より大きいほど「sumが良いと勝ち、悪いと負ける」= sumがよく効く選手
    R.round(3).reset_index().to_csv("data/racer_sum.csv", index=False)
    print("全体 sumプラス時 実際÷AI", round(gp, 2), " マイナス時", round(gn, 2))
    R2 = R[(R.n_p >= 20) & (R.n_n >= 20)]
    print("sumがよく効く選手(出走20以上ずつ)"); print(R2.sort_values("sum_sens", ascending=False).head(8).round(2).to_string())
    print("sumがあまり効かない選手"); print(R2.sort_values("sum_sens").head(8).round(2).to_string())

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "20270101")
