"""ボート 展開AI(12/7): 各艇が「逃げ・差し・まくり・まくり差し・抜き(恵まれ含む)」のどれで1着になるか(6クラス: 0=1着でない)。
  展示前: PRE(出走表・選手・モーター指数など)。2023〜24で学習、2025で早期終了、2026で確認
  展示後: PRE + 展示(タイム・スタート展示・進入・オリ展・sum・スリット)。2025年1〜11月で学習、12月で早期終了、2026で確認
レースの中で「どの艇がどの決まり手で1着」の確率の合計が1になるように直して使う。
"""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from features import PRE, POST_T, KEY, sum_theory
from slit import add_slit

KM = {"逃げ": 1, "差し": 2, "まくり": 3, "まくり差し": 4, "抜き": 5, "恵まれ": 5}
NAMES = ["逃げ", "差し", "まくり", "まくり差し", "抜き"]
ORIF = ["ori_lap", "ori_lap_rk", "ori_lap_dev", "ori_half", "ori_turn", "ori_turn_rk", "ori_turn_dev", "ori_str", "ori_str_rk", "ori_str_dev", "sum_dev", "sum_rk"]


def load():
    f = pd.read_parquet("data/feat.parquet")
    f = f[f["finish"].notna()].copy()
    r = pd.read_csv("data/result.csv", usecols=["date", "jcd", "rno", "kimarite"], low_memory=False).dropna().drop_duplicates(KEY)
    f = f.merge(r, on=KEY, how="left")
    f = f[f["kimarite"].isin(list(KM))].copy()
    f["y"] = np.where(f["win"] == 1, f["kimarite"].map(KM), 0).astype(int)
    f = f[f.groupby(KEY)["y"].transform("max") > 0]
    pick = {int(k): v for k, v in json.load(open("data/sum_pick.json")).items()}
    f = sum_theory(f, pick); f = add_slit(f)
    f["jcd"] = f["jcd"].astype("category"); f["ym"] = f["date"].astype(str).str[:6]
    return f


def race_norm(Z, key):
    W = pd.DataFrame(Z[:, 1:], index=key.index)
    s = W.sum(1).groupby(key).transform("sum")
    return W.div(s, axis=0).values


def evaluate(te, W, name):
    T = te[KEY + ["y"]].copy()
    rk = pd.DataFrame(W, index=te.index, columns=NAMES).groupby([te[k] for k in KEY]).sum()
    act = te[te.y > 0].drop_duplicates(KEY).set_index(KEY)["y"]
    rk = rk.join(act.rename("act"), how="inner")
    ll = -np.log(np.clip(rk.apply(lambda r: r[NAMES].iloc[int(r.act) - 1], axis=1), 1e-9, 1)).mean()
    base = rk.act.value_counts(normalize=True); llb = -np.log(rk.act.map(base)).mean()
    print(f"\n[{name}] 2026 {len(rk)}レース 決まり手の対数損失 {ll:.4f}(いつも同じ割合だと {llb:.4f})")
    for i, k in enumerate(NAMES, 1):
        b = pd.cut(rk[k], [0, .05, .1, .2, .3, .5, .7, 1])
        print(f"  {k}: 予想{rk[k].mean():.3f} 実際{(rk.act == i).mean():.3f}  ", rk.groupby(b, observed=True).apply(lambda d: f"{len(d)}R {d[k].mean():.2f}→{(d.act == i).mean():.2f}").to_dict())
    return ll


def main():
    f = load()
    P = dict(objective="multiclass", num_class=6, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=2)
    out = {}
    FP = PRE
    FT = PRE + POST_T + [c for c in ORIF if c in f.columns]
    for name, F, tr, va in (("pre", FP, f.ym.str[:4].isin(["2023", "2024"]), f.ym.str[:4] == "2025"),
                            ("post", FT, (f.ym >= "202501") & (f.ym < "202512") & f.ex_st.notna(), (f.ym == "202512") & f.ex_st.notna())):
        te = f[f.ym.str[:4] == "2026"]
        if name == "post": te = te[te.ex_st.notna()]
        m = lgb.train(P, lgb.Dataset(f.loc[tr, F], f.loc[tr, "y"]), 3000, valid_sets=[lgb.Dataset(f.loc[va, F], f.loc[va, "y"])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        Z = m.predict(te[F], num_iteration=m.best_iteration)
        W = race_norm(Z, te[KEY].astype(str).agg("_".join, axis=1))
        evaluate(te, W, "展示前" if name == "pre" else "展示後")
        # 本番用: 学習+早期終了の期間を合わせて、同じ回数(×1.1)で学習し直す
        full = f[tr | va]
        mf = lgb.train(P, lgb.Dataset(full[F], full["y"]), int(m.best_iteration * 1.1))
        mf.save_model(f"models/kim_{name}.txt"); out[name] = F
    json.dump(out, open("models/kim_feats.json", "w"))


if __name__ == "__main__":
    main()
