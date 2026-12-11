"""ボート: 予選突破理論(12/11)。節が始まる前の出走表だけで、その節で予選を突破する(準優勝戦か優勝戦に乗る)選手を当てる。
材料(節の初日の番組表から): 全国・当地の勝率と2連率、級別、年齢、体重、モーター・ボートの2連率、モーター指数、
  節の中での順位(勝率・モーター)、節のレベル(A1の人数・平均勝率)、初日に乗るレースの種類(ドリーム・特選など)と枠、
  その選手の過去の予選突破率(これまでの節で準優に乗った割合)、当地での過去の予選突破率
学習: 2022〜2025年の節 / 確認: 2026年の節(学習に使っていない)
使い方: python scripts/yosen.py        → 確認の結果を表示し、models/yosen.txt と snap/yosen_hist.csv を保存
"""
import os, re, sys, json, numpy as np, pandas as pd, lightgbm as lgb

FEATS = ["nat_win", "nat_2r", "loc_win", "loc_2r", "cls_n", "age", "bweight", "motor_2r", "boat_2r",
         "rk_nat", "rk_nat_pct", "rk_motor", "rk_loc", "n_racers", "n_a1", "mean_nat", "nat_dev",
         "d1_spec", "d1_boat", "d1_n", "hist_n", "hist_rate", "hist_loc_n", "hist_loc_rate", "loc_n0"]
SPEC = ("ドリーム", "特選", "特賞", "選抜", "記者", "特別", "優秀")


def meets(p):
    """番組表(1行=1レース1艇)に節の番号をつける: 場 + 節の名前(○日目を除く) + 日付が続いているか"""
    p = p.copy()
    p["mt"] = p["title"].astype(str).str.replace(r"\s*(\d+日目|初日|最終日)\s*$", "", regex=True).str.strip()
    p["day"] = p["title"].astype(str).str.extract(r"(\d+)日目")[0].astype(float)
    p["d"] = pd.to_datetime(p["date"].astype(str), format="%Y%m%d")
    k = p[["jcd", "mt", "d"]].drop_duplicates().sort_values(["jcd", "mt", "d"])
    k["new"] = (k.groupby(["jcd", "mt"])["d"].diff().dt.days.fillna(99) > 2)
    k["meet"] = k["new"].cumsum()
    return p.merge(k[["jcd", "mt", "d", "meet"]], on=["jcd", "mt", "d"])


def build(p):
    """1行=1節1選手。目的(passed)と、節の初日の材料"""
    p = meets(p)
    rc = p["race_class"].astype(str)
    p["is_semi"] = rc.str.contains("準優"); p["is_final"] = rc.str.contains("優勝戦") & ~p["is_semi"]
    M = p.groupby("meet").agg(has_semi=("is_semi", "any"), d0=("d", "min"), d1=("d", "max"), jcd=("jcd", "first"))
    S = p.groupby(["meet", "toban"]).agg(passed=("is_semi", "any"), fin=("is_final", "any")).reset_index()
    S["passed"] = S["passed"] | S["fin"]
    first = p.merge(M[["d0"]], left_on="meet", right_index=True)
    first = first[first["d"] == first["d0"]]                       # 節の初日の番組
    d1 = first.groupby(["meet", "toban"]).agg(d1_n=("rno", "size"), d1_boat=("boat", "mean"),
                                              d1_spec=("race_class", lambda x: int(any(any(s in str(v) for s in SPEC) for v in x)))).reset_index()
    info = first.sort_values("rno").drop_duplicates(["meet", "toban"])[["meet", "toban", "date", "jcd", "nat_win", "nat_2r", "loc_win", "loc_2r", "cls", "age", "bweight", "motor_2r", "boat_2r"]]
    X = info.merge(d1, on=["meet", "toban"]).merge(S, on=["meet", "toban"], how="left").merge(M[["has_semi", "d0", "d1"]], left_on="meet", right_index=True)
    X["days"] = (X["d1"] - X["d0"]).dt.days + 1
    X["cls_n"] = X["cls"].map({"A1": 4, "A2": 3, "B1": 2, "B2": 1})
    g = X.groupby("meet")
    X["n_racers"] = g["toban"].transform("size"); X["n_a1"] = g["cls_n"].transform(lambda s: (s == 4).sum()); X["mean_nat"] = g["nat_win"].transform("mean")
    X["nat_dev"] = X["nat_win"] - X["mean_nat"]
    X["rk_nat"] = g["nat_win"].rank(ascending=False, method="min"); X["rk_nat_pct"] = X["rk_nat"] / X["n_racers"]
    X["rk_motor"] = g["motor_2r"].rank(ascending=False, method="min"); X["rk_loc"] = g["loc_win"].rank(ascending=False, method="min")
    X["loc_n0"] = (X["loc_win"] <= 0).astype(int)
    # 過去の予選突破率(その節より前の、準優のある節だけ)
    X = X.sort_values("d0")
    H = X[X.has_semi][["toban", "jcd", "d0", "passed"]].copy(); H["passed"] = H["passed"].astype(float)
    for by, nm in ((["toban"], "hist"), (["toban", "jcd"], "hist_loc")):
        H[nm + "_n"] = H.groupby(by).cumcount(); H[nm + "_s"] = H.groupby(by)["passed"].cumsum() - H["passed"]
    X = X.merge(H[["toban", "jcd", "d0", "hist_n", "hist_s", "hist_loc_n", "hist_loc_s"]], on=["toban", "jcd", "d0"], how="left")
    for nm in ("hist", "hist_loc"):
        X[nm + "_rate"] = (X[nm + "_s"] + 2 * 0.35) / (X[nm + "_n"] + 2)
    return X


P = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=2)


def main():
    p = pd.read_csv("data/program.csv", low_memory=False)
    X = build(p)
    X = X[X.has_semi & X.passed.notna()].copy(); X["passed"] = X["passed"].astype(int)
    X["y"] = X["d0"].dt.year
    tr = X[(X.y <= 2024)]; va = X[X.y == 2025]; te = X[X.y == 2026].copy()
    m = lgb.train(P, lgb.Dataset(tr[FEATS], tr.passed), 3000, valid_sets=[lgb.Dataset(va[FEATS], va.passed)], callbacks=[lgb.early_stopping(100, verbose=False)])
    te["p"] = m.predict(te[FEATS], num_iteration=m.best_iteration)
    from sklearn.metrics import roc_auc_score
    print("2026年", te.meet.nunique(), "節", len(te), "人  予選突破した割合", round(te.passed.mean(), 3))
    print("AUC  AI", round(roc_auc_score(te.passed, te.p), 3), " 全国勝率だけ", round(roc_auc_score(te.passed, te.nat_win), 3))
    # 節ごとに、突破する人数(実際に突破した人数)ぶん上から選んだときの当たり
    def topk(col):
        hit = tot = 0
        for _, g in te.groupby("meet"):
            k = int(g.passed.sum()); top = g.nlargest(k, col); hit += top.passed.sum(); tot += k
        return hit / tot
    print("突破する人数ぶん上から選んだ当たり  AI", round(topk("p"), 3), " 全国勝率順", round(topk("nat_win"), 3))
    te["rk_p"] = te.groupby("meet")["p"].rank(ascending=False, method="first"); te["k"] = te.groupby("meet")["passed"].transform("sum")
    sur = te[(te.rk_p <= te.k) & (te.rk_nat > te.k)]; dan = te[(te.rk_nat <= te.k / 2) & (te.p < 0.5)]
    print(f"意外な突破候補(勝率順では圏外、AIでは圏内) {len(sur)}人 突破 {sur.passed.mean():.3f} (勝率順で同じ順位帯の人全体 {te[te.rk_nat > te.k].passed.mean():.3f})")
    print(f"上位なのに危ない(勝率順で上位半分、AIは50%未満) {len(dan)}人 突破 {dan.passed.mean():.3f} (勝率上位半分の全体 {te[te.rk_nat <= te.k / 2].passed.mean():.3f})")
    for b in [0, .2, .4, .6, .8, 1.01]: pass
    te["pb"] = pd.cut(te.p, [0, .2, .4, .6, .8, 1]); print(te.groupby("pb", observed=True).agg(人=("passed", "size"), AI=("p", "mean"), 実際=("passed", "mean")).round(3))
    imp = pd.Series(m.feature_importance("gain"), index=FEATS); print((imp / imp.sum()).sort_values(ascending=False).head(10).round(3).to_dict())
    # 本番用: 全期間で学習し直して保存。過去の予選突破の成績も保存
    mf = lgb.train(P, lgb.Dataset(X[FEATS], X.passed), int(m.best_iteration * 1.1)); mf.save_model("models/yosen.txt")
    H = X.groupby("toban").agg(hist_n=("passed", "size"), hist_s=("passed", "sum")).reset_index()
    HL = X.groupby(["toban", "jcd"]).agg(hist_loc_n=("passed", "size"), hist_loc_s=("passed", "sum")).reset_index()
    H.to_csv("snap/yosen_hist.csv", index=False); HL.to_csv("snap/yosen_hist_loc.csv", index=False)
    te[["meet", "toban", "jcd", "date", "p", "passed", "rk_nat", "k"]].to_parquet("data/yosen_test.parquet")


if __name__ == "__main__":
    main()
