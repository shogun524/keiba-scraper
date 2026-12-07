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

# 12/7: 前付けのレース(展示で枠と違うコースに入った艇がいる)を除いて、選手と場の「sumの成績」を作る
#   選手: sumが良いとき(+0.1超)・悪いとき(-0.1未満)の「実際÷展示前AI」の比(sum_sens2)、ふだんのsumの値の平均(r_val)、sumで1位のときの1着率(r_top_w)
#   場×コース: sumが良いとき・悪いときの比(v_sens)、sum1位のときの1着率(v_top_w)
EXT = ["sum_sens2", "sum_sens2_x", "r_val", "r_val_n", "r_top_w", "v_sens", "v_sens_x", "v_top_w"]

def ext_stats(past, k=3.0):
    d = past[~past["_mae"]]
    a, b = d[d.val > 0.1], d[d.val < -0.1]
    gp, gn = a.win.sum() / a.pre.sum(), b.win.sum() / b.pre.sum()
    A = a.groupby("toban").agg(w_p=("win", "sum"), e_p=("pre", "sum")); B = b.groupby("toban").agg(w_n=("win", "sum"), e_n=("pre", "sum"))
    R = A.join(B, how="outer").fillna(0); R["sum_sens2"] = ((R.w_p + k * gp) / (R.e_p + k)) / ((R.w_n + k * gn) / (R.e_n + k))
    V = d.groupby("toban").val.agg(["mean", "size"]); R = R.join(V.rename(columns={"mean": "r_val", "size": "r_val_n"}), how="outer")
    t = d[d.sum_rk == 1]; gw = t.win.mean(); T = t.groupby("toban").win.agg(["sum", "size"]); R["r_top_w"] = (T["sum"] + 5 * gw) / (T["size"] + 5)
    d = d.assign(_vc=d["jcd"].astype(int) * 10 + d["_c"].astype(int)); a, b = d[d.val > 0.1], d[d.val < -0.1]
    VA = a.groupby("_vc").agg(w_p=("win", "sum"), e_p=("pre", "sum")); VB = b.groupby("_vc").agg(w_n=("win", "sum"), e_n=("pre", "sum"))
    VV = VA.join(VB, how="outer").fillna(0); VV["v_sens"] = ((VV.w_p + 20 * gp) / (VV.e_p + 20)) / ((VV.w_n + 20 * gn) / (VV.e_n + 20))
    tv = t.assign(_vc=t["jcd"].astype(int) * 10 + t["_c"].astype(int)).groupby("_vc").win.agg(["sum", "size"]); VV["v_top_w"] = (tv["sum"] + 20 * gw) / (tv["size"] + 20)
    return R[["sum_sens2", "r_val", "r_val_n", "r_top_w"]], VV[["v_sens", "v_top_w"]]

def add_ext(f, ext=None):
    f = f.copy()
    f["_c"] = f["ex_course"].where(f["ex_course"].notna(), f["boat"])
    f["_mae"] = f.groupby(KEY)["ex_course"].transform(lambda x: bool(((x.notna()) & (x != f.loc[x.index, "boat"])).any()))
    out = []
    for m, g in f.groupby("ym"):
        past = f[(f.ym < m) & f.finish.notna()]
        if ext is not None: R, V = ext
        elif len(past) < 5000: out.append(g.assign(**{c: np.nan for c in EXT})); continue
        else: R, V = ext_stats(past)
        g = g.merge(R, left_on="toban", right_index=True, how="left")
        g["_vc"] = g["jcd"].astype(int) * 10 + g["_c"].astype(int); g = g.merge(V, left_on="_vc", right_index=True, how="left")
        out.append(g)
    f = pd.concat(out)
    f["sum_sens2_x"] = np.log(f["sum_sens2"].fillna(1.0)) * f["val"]; f["v_sens_x"] = np.log(f["v_sens"].fillna(1.0)) * f["val"]
    return f

def main():
    f = load(); f["ym"] = f["date"].astype(str).str[:6]
    f = f[f.finish.notna()].copy()
    f["val"] = -f["sum_dev"]
    pm = lgb.Booster(model_file="models/pre_win.txt"); f["pre"] = pm.predict(f[PRE]); f["pre"] = f["pre"] / f.groupby(KEY)["pre"].transform("sum")
    for tg in ["win", "top2", "top3"]:
        bm = lgb.Booster(model_file=f"models/post_{tg}.txt"); f[f"base_{tg}"] = bm.predict(f[PRE + POST_T], raw_score=True)
    f = add_racer_monthly(f)
    f = add_ext(f)
    tr = f[f.ym < "202512"]; va = f[f.ym == "202512"]; te = f[f.ym >= "202601"].copy()
    print("学習 2025/01-11 早期終了 2025/12 テスト 2026", te.groupby(KEY).ngroups, "races")
    res = {}
    NAMES = ("sumのみ", "sum+選手", "sum+選手+場(前付け除く)")
    for name, feats in zip(NAMES, (FEATS, FEATS + ["sum_sens", "sum_sens_x"], FEATS + ["sum_sens", "sum_sens_x"] + EXT)):
        for tg in ["win"]:
            m = lgb.train(P, lgb.Dataset(tr[feats], tr[tg], init_score=tr[f"base_{tg}"]), 3000,
                          valid_sets=[lgb.Dataset(va[feats], va[tg], init_score=va[f"base_{tg}"])], callbacks=[lgb.early_stopping(100, verbose=False)])
            te[f"p_{name}"] = 1 / (1 + np.exp(-(m.predict(te[feats], num_iteration=m.best_iteration, raw_score=True) + te[f"base_{tg}"])))
            res[name] = (feats, m.best_iteration)
    te["p_post"] = 1 / (1 + np.exp(-te["base_win"])); te["p_pre"] = te["pre"]
    for c in ["p_pre", "p_post"] + ["p_" + n for n in NAMES]:
        print(c, evaluate(te, c)[0])
    # 選手・場の「sumの成績」(2025〜26、前付け除く): sumが良いとき・悪いときの1着率
    d = f[f.finish.notna() & ~f["_mae"]]
    print("場×コース sumで1位のときの1着率(上位・下位)"); vv = d[d.sum_rk == 1].assign(_vc=d["jcd"].astype(int) * 10 + d["_c"].astype(int)).groupby("_vc").win.agg(["mean", "size"])
    vv = vv[vv["size"] >= 100].sort_values("mean"); print(vv.head(5).round(3).to_dict(), vv.tail(5).round(3).to_dict())
    # 良かったほうで、全期間を使って作り直し
    best = min(list(NAMES), key=lambda n: evaluate(te, "p_" + n)[0]["logloss"])
    feats, it = res[best]; print("採用:", best)
    full = f.copy()
    for tg in ["win", "top2", "top3"]:
        mf = lgb.train(P, lgb.Dataset(full[feats], full[tg], init_score=full[f"base_{tg}"]), max(it, 20))
        mf.save_model(f"models/post2_{tg}.txt")
    json.dump(feats, open("models/post2_feats.json", "w"))
    if "sum_sens" in feats:
        R = racer_sens(f)
        if "sum_sens2" in feats:
            R2, V2 = ext_stats(f[f.finish.notna()]); R = R.join(R2, how="outer")
            V2.round(4).reset_index().to_csv("snap/venue_sum.csv", index=False)
        R.round(4).reset_index().to_csv("snap/racer_sum.csv", index=False)

if __name__ == "__main__":
    main()
