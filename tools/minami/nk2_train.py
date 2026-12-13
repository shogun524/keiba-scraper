"""
南関東AI 第2版の学習と確認(12/14)。

  python tools/minami/nk2_train.py data/nar_results.csv data/nar_wf_preds.parquet

1. 2024〜25年で学習 → 2026年で 市場だけ / 市場+AI / 市場+AI+新要素 を比べる(対数損失。小さいほど良い)
2. 全期間(2024〜2026)で学習し直して tools/minami/nk2_models/ に保存
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nk2  # noqa: E402

P = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, seed=1)
BASE = ["l_mk", "l_ai", "l_a3"]
TARGETS = {"y2": "2着", "y3": "3着", "yt": "3着内"}


def load(results_csv, wf):
    r = nk2.prep(pd.read_csv(results_csv, dtype={"race_id": str}))
    jt = nk2.jockey_table(r)
    f = nk2.make_feats(r, jt)
    f = f[f["track_code"].isin(nk2.NK) & (f["date"] >= "2024-01-01") & f["finish"].notna() & (f["odds"] > 0)].copy()
    w = pd.read_parquet(wf)[["race_id", "umaban", "ai_win", "ai_top3"]]
    w["race_id"] = w["race_id"].astype(str)
    f = f.merge(w, on=["race_id", "umaban"], how="inner")
    f["mk"] = (1 / f["odds"]) / f.groupby("race_id")["odds"].transform(lambda o: (1 / o).sum())
    f["ai"] = f["ai_win"] / f.groupby("race_id")["ai_win"].transform("sum")
    f["l_mk"], f["l_ai"], f["l_a3"] = nk2.lg(f["mk"]), nk2.lg(f["ai"]), nk2.lg(f["ai_top3"].clip(1e-4, 0.999))
    f["y2"], f["y3"], f["yt"] = (f["finish"] == 2).astype(int), (f["finish"] == 3).astype(int), (f["finish"] <= 3).astype(int)
    return f


def fit(tr, y):
    b = LogisticRegression(C=100, max_iter=3000).fit(tr[BASE], tr[y])
    ds = lgb.Dataset(tr[nk2.NEW], tr[y], init_score=b.decision_function(tr[BASE]))
    cv = lgb.cv(P, ds, num_boost_round=1500, nfold=4, stratified=False, callbacks=[lgb.early_stopping(50, verbose=False)])
    nb = len(list(cv.values())[0])
    return b, lgb.train(P, ds, num_boost_round=nb), nb


def pred(b, m, d):
    return 1 / (1 + np.exp(-(b.decision_function(d[BASE]) + m.predict(d[nk2.NEW], raw_score=True))))


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main():
    f = load(sys.argv[1], sys.argv[2])
    tr, te = f[f["date"] < "2026-01-01"], f[f["date"] >= "2026-01-01"]
    rep = {}
    for y, nm in TARGETS.items():
        mk = LogisticRegression(C=100, max_iter=3000).fit(tr[["l_mk"]], tr[y])
        ma = LogisticRegression(C=100, max_iter=3000).fit(tr[BASE], tr[y])
        b, m, nb = fit(tr, y)
        rep[nm] = {"市場だけ": round(ll(te[y], mk.predict_proba(te[["l_mk"]])[:, 1]), 5),
                   "市場+AI": round(ll(te[y], ma.predict_proba(te[BASE])[:, 1]), 5),
                   "市場+AI+新要素": round(ll(te[y], pred(b, m, te)), 5), "木": nb}
        print(nm, rep[nm], flush=True)
    out = os.path.join(HERE, "nk2_models")
    os.makedirs(out, exist_ok=True)
    meta = {"check_2026": rep, "base": BASE, "new": nk2.NEW, "rows": len(f), "last_date": str(f["date"].max().date()), "models": {}}
    for y in TARGETS:
        b, m, nb = fit(f, y)
        m.save_model(os.path.join(out, f"{y}.txt"))
        meta["models"][y] = {"coef": b.coef_[0].tolist(), "b": float(b.intercept_[0]), "trees": nb}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("保存:", out)


if __name__ == "__main__":
    main()
