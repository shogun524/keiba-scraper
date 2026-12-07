"""展示後AI(直前情報+オリ展+sum理論つき)。BOATCASTのある期間だけで学習。
検証: 最後の1か月をテストに残して、展示前AI・展示タイムだけのAIと比べる → そのあと全期間で作り直して保存"""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from features import PRE, POST_T, POST_O, KEY, sum_theory, in_race
from train_eval import evaluate

FEATS = PRE + POST_T + ["ori_lap", "ori_lap_rk", "ori_lap_dev", "ori_half", "ori_turn", "ori_turn_rk", "ori_turn_dev", "ori_str", "ori_str_rk", "ori_str_dev", "sum_dev", "sum_rk"]
P = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=3.0, verbose=-1, num_threads=2)

def load():
    pick = {int(k): v for k, v in json.load(open("data/sum_pick.json")).items()}
    f = pd.read_parquet("data/feat.parquet")
    f = f[f["tenji"].notna() & f["ex_st"].notna() & (f["finish"].notna() | f["fin_raw"].notna())].copy()
    f = sum_theory(f, pick)
    from slit import add_slit; f = add_slit(f)   # 12/7: スリットアラート(sumの値を使うので sum_theory の後)
    f["jcd"] = f["jcd"].astype("category")
    return f

def racer_sens(d, k=3.0):
    """d: 結果つきの行(pre=展示前AIの1着率, val=sumの値)。sumがプラスのときとマイナスのときの「実際÷展示前AI」の比(縮小推定)"""
    a, b = d[d.val > 0.1], d[d.val < -0.1]
    gp, gn = a.win.sum() / a.pre.sum(), b.win.sum() / b.pre.sum()
    A = a.groupby("toban").agg(w_p=("win", "sum"), e_p=("pre", "sum")); B = b.groupby("toban").agg(w_n=("win", "sum"), e_n=("pre", "sum"))
    R = A.join(B, how="outer").fillna(0)
    R["sum_sens"] = ((R.w_p + k * gp) / (R.e_p + k)) / ((R.w_n + k * gn) / (R.e_n + k))
    return R[["sum_sens"]]

def add_racer_monthly(f):
    """その月より前のデータだけで作った選手の「sumの効きやすさ」を付ける(答えを先に見ない)"""
    out = []
    for m, g in f.groupby("ym"):
        past = f[(f.ym < m) & f.finish.notna()]
        if len(past) < 5000:
            g = g.assign(sum_sens=np.nan)
        else:
            g = g.merge(racer_sens(past), left_on="toban", right_index=True, how="left")
        out.append(g)
    f = pd.concat(out)
    f["sum_sens_x"] = np.log(f["sum_sens"].fillna(1.0)) * f["val"]
    return f

def main():
    f = load(); f["ym"] = f["date"].astype(str).str[:6]
    f = f[f.finish.notna()].copy()
    f["val"] = -f["sum_dev"]
    pm = lgb.Booster(model_file="models/pre_win.txt"); f["pre"] = pm.predict(f[PRE]); f["pre"] = f["pre"] / f.groupby(KEY)["pre"].transform("sum")
    for tg in ["win", "top2", "top3"]:
        bm = lgb.Booster(model_file=f"models/post_{tg}.txt"); f[f"base_{tg}"] = bm.predict(f[PRE + POST_T], raw_score=True)
    f = add_racer_monthly(f)
    tr = f[f.ym < "202512"]; va = f[f.ym == "202512"]; te = f[f.ym >= "202601"].copy()
    print("学習 2025/01-11 早期終了 2025/12 テスト 2026", te.groupby(KEY).ngroups, "races")
    res = {}
    for name, feats in (("sumのみ", FEATS), ("sum+選手", FEATS + ["sum_sens", "sum_sens_x"])):
        for tg in ["win"]:
            m = lgb.train(P, lgb.Dataset(tr[feats], tr[tg], init_score=tr[f"base_{tg}"]), 3000,
                          valid_sets=[lgb.Dataset(va[feats], va[tg], init_score=va[f"base_{tg}"])], callbacks=[lgb.early_stopping(100, verbose=False)])
            te[f"p_{name}"] = 1 / (1 + np.exp(-(m.predict(te[feats], num_iteration=m.best_iteration, raw_score=True) + te[f"base_{tg}"])))
            res[name] = (feats, m.best_iteration)
    te["p_post"] = 1 / (1 + np.exp(-te["base_win"])); te["p_pre"] = te["pre"]
    for c in ["p_pre", "p_post", "p_sumのみ", "p_sum+選手"]:
        print(c, evaluate(te, c)[0])
    # 良かったほうで、全期間を使って作り直し
    best = min(["sumのみ", "sum+選手"], key=lambda n: evaluate(te, "p_" + n)[0]["logloss"])
    feats, it = res[best]; print("採用:", best)
    full = f.copy()
    for tg in ["win", "top2", "top3"]:
        mf = lgb.train(P, lgb.Dataset(full[feats], full[tg], init_score=full[f"base_{tg}"]), max(it, 20))
        mf.save_model(f"models/post2_{tg}.txt")
    json.dump(feats, open("models/post2_feats.json", "w"))
    if "sum_sens" in feats:
        racer_sens(f).round(4).reset_index().to_csv("snap/racer_sum.csv", index=False)

if __name__ == "__main__":
    main()
