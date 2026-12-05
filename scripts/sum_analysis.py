"""sum理論の分析。sum = 一周 + 展示 + (直線 か まわり足 のどちらか1つ)
1) 場ごと: 直線を足すsumと、まわり足を足すsumのどちらが1着・2-3着をよく当てるか
   (枠と選手の強さをそろえたロジスティック回帰の当てはまりで比較) → data/sum_pick.json
2) 場ごとの「sum順位別の1着率・2-3着率」(枠をそろえるため、1号艇とそれ以外に分けて)
3) 選手ごと: sumが上位(1-2位)のときの1着率が、その選手の普段の1着率より何倍か(縮小推定) → data/racer_sum.csv
引数 end: この日付より前のデータだけで作る
"""
import sys, os, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(__file__))
from features import sum_theory, KEY

NAME = {1:"桐生",2:"戸田",3:"江戸川",4:"平和島",5:"多摩川",6:"浜名湖",7:"蒲郡",8:"常滑",9:"津",10:"三国",11:"びわこ",12:"住之江",
        13:"尼崎",14:"鳴門",15:"丸亀",16:"児島",17:"宮島",18:"徳山",19:"下関",20:"若松",21:"芦屋",22:"福岡",23:"唐津",24:"大村"}

def ll(g, col, y):
    X = pd.concat([g[[col]] / g[col].std(), g[["nat_win_dev", "rb_win_dev"]].fillna(0), pd.get_dummies(g["boat"], prefix="b", drop_first=True)], axis=1).astype(float)
    m = LogisticRegression(max_iter=500).fit(X, y)
    p = m.predict_proba(X)[:, 1].clip(1e-6, 1 - 1e-6)
    return float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), float(m.coef_[0][0])

def main(end):
    f = pd.read_parquet("data/feat.parquet")
    f = f[(f["date"].astype(str) < end) & f["finish"].notna() & f["tenji"].notna()]
    f = f[f["ori_lap"].notna() | f["ori_half"].notna()]
    pick, rows = {}, []
    for j, g in f.groupby("jcd"):
        res = {"場": NAME[int(j)], "jcd": int(j)}
        cand = {}
        for k in ["str", "turn"]:
            gg = sum_theory(g.copy(), {int(j): k})
            gg = gg[gg[("ori_str" if k == "str" else "ori_turn")].notna()].dropna(subset=["sum_dev"])
            if gg.groupby(KEY).ngroups < 300: continue
            w = gg["win"].values; t = gg["finish"].isin([2, 3]).astype(int).values
            lw, cw = ll(gg, "sum_dev", w); lt, ct = ll(gg, "sum_dev", t)
            cand[k] = lw
            res.update({f"{k}_races": gg.groupby(KEY).ngroups, f"{k}_1着効き": round(-cw, 3), f"{k}_2-3着効き": round(-ct, 3), f"{k}_ll": round(lw, 5)})
        if not cand: continue
        pick[int(j)] = max(cand, key=cand.get)
        res["採用"] = "直線" if pick[int(j)] == "str" else "まわり足"
        rows.append(res)
    json.dump(pick, open("data/sum_pick.json", "w"), indent=1)
    R = pd.DataFrame(rows); print(R.to_string())
    # 場ごと・sum順位ごとの成績(採用した組み合わせで)
    d = sum_theory(f.copy(), pick).dropna(subset=["sum_rk"])
    d["in1"] = np.where(d["boat"] == 1, "1号艇", "2-6号艇")
    T = d.groupby(["jcd", "in1", "sum_rk"]).agg(n=("win", "size"), win=("win", "mean"), t23=("finish", lambda x: x.isin([2, 3]).mean())).round(3).reset_index()
    T.to_csv("data/sum_by_venue.csv", index=False)
    print(d.groupby(["in1", "sum_rk"])[["win"]].mean().unstack(0).round(3))
    # 選手ごと
    g = d.groupby("toban").agg(n=("win", "size"), w=("win", "sum"))
    t = d[d["sum_rk"] <= 2].groupby("toban").agg(n_top=("win", "size"), w_top=("win", "sum"))
    g = g.join(t, how="left").fillna(0)
    base = g["w"] / g["n"].clip(1)
    allr = d[d["sum_rk"] <= 2]["win"].mean() / d["win"].mean()   # 全体: sum上位だと普段の何倍勝つか
    k = 20
    g["sum_lift"] = ((g["w_top"] + k * allr * base) / ((g["n_top"] * base).clip(1e-6) + k * base).clip(1e-6)).where(g["n"] >= 10)
    g.reset_index().to_csv("data/racer_sum.csv", index=False)
    print("全体: sum1-2位のときの1着率は普段の", round(allr, 2), "倍")
    print(g[g.n >= 40].sort_values("sum_lift", ascending=False).head(5).round(2).to_string())

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "20260101")
