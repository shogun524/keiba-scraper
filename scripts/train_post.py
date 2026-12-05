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
    f["jcd"] = f["jcd"].astype("category")
    return f

def add_racer(f):
    """選手ごとの「sumの効きやすさ」(sum_effect.py が作る data/racer_sum.csv)"""
    R = pd.read_csv("data/racer_sum.csv")[["toban", "sum_sens"]]
    f = f.drop(columns=[c for c in ["sum_sens", "sum_sens_x"] if c in f]).merge(R, on="toban", how="left")
    f["sum_sens_x"] = np.log(f["sum_sens"].fillna(1.0)) * (-f["sum_dev"])
    return f

def main():
    import sum_effect
    f = load(); f["ym"] = f["date"].astype(str).str[:6]
    months = sorted(f["ym"].unique()); test_m = months[-1] if f[f.ym == months[-1]].groupby(KEY).ngroups > 3000 else months[-2]
    # 展示タイムまでのAI(2023-24の大量データで学習済み)の出力を土台にして、BOATCASTの分だけ上乗せで学習する
    for tg in ["win", "top2", "top3"]:
        bm = lgb.Booster(model_file=f"models/post_{tg}.txt"); f[f"base_{tg}"] = bm.predict(f[PRE + POST_T], raw_score=True)
    sum_effect.main(test_m + "01")          # テスト月より前だけで選手の効きやすさを作る(テストの答えを使わない)
    f = add_racer(f)
    tr, te = f[f.ym < test_m], f[f.ym == test_m].copy()
    va = tr[tr.ym == tr.ym.max()]; tr2 = tr[tr.ym < tr.ym.max()]
    print("学習", sorted(tr2.ym.unique()), "早期終了", va.ym.max(), "テスト", test_m, "races", te.groupby(KEY).ngroups)
    fa = None
    for tg in ["win", "top2", "top3"]:
        m = lgb.train(P, lgb.Dataset(tr2[FEATS], tr2[tg], init_score=tr2[f"base_{tg}"]), 3000,
                      valid_sets=[lgb.Dataset(va[FEATS], va[tg], init_score=va[f"base_{tg}"])], callbacks=[lgb.early_stopping(100, verbose=False)])
        te[f"p_post2_{tg}"] = 1 / (1 + np.exp(-(m.predict(te[FEATS], num_iteration=m.best_iteration, raw_score=True) + te[f"base_{tg}"])))
        if tg == "win":
            best = m.best_iteration
            imp = pd.Series(m.feature_importance("gain"), index=FEATS).sort_values(ascending=False); print((imp / imp.sum()).head(12).round(3).to_dict())
        # 全期間で作り直し(同じ回数)
        if fa is None:
            sum_effect.main("20990101"); fa = add_racer(f)   # 本番用: 全期間で作り直す
        mf = lgb.train(P, lgb.Dataset(fa[FEATS], fa[tg], init_score=fa[f"base_{tg}"]), max(m.best_iteration, 20))
        mf.save_model(f"models/post2_{tg}.txt")
    for name in ["pre", "post"]:
        feats = PRE if name == "pre" else PRE + POST_T
        mm = lgb.Booster(model_file=f"models/{name}_win.txt"); te[f"p_{name}_win"] = mm.predict(te[feats])
    for c in ["p_pre_win", "p_post_win", "p_post2_win"]:
        print(c, evaluate(te, c)[0])
    json.dump(FEATS, open("models/post2_feats.json", "w"))

if __name__ == "__main__":
    main()
