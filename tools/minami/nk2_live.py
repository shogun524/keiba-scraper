"""
南関東AI 第2版を当日の出走馬に使う(build_site.py から呼ぶ)。

  predict(df, day, results_csv, today_rows) -> DataFrame(race_id, umaban, p2, p3, pt, 脚質など)
    df         : build_site.to_jra の出走表(odds_win・pred_win_norm・pred_top3_norm 入り)
    results_csv: data/nar_results.csv(過去の結果。毎晩更新)
    today_rows : その日に終わったレースの各馬 [{race_id, race_no, umaban, finish, c1, c4, head_count}, ...]
過去の結果は大きいので、使う列だけを data/nk2_cache.pkl に置いて、ファイルが新しくなったときだけ作り直す。
"""
import os
import pickle
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nk2  # noqa: E402

COLS = ["race_id", "race_date", "track_code", "race_no", "distance", "head_count", "finish", "waku", "umaban", "horse",
        "jockey", "odds", "horse_weight", "weight_diff", "c1", "c4"]


def _hist(results_csv):
    cache = os.path.join(os.path.dirname(results_csv), "nk2_cache.pkl")
    mt = os.path.getmtime(results_csv)
    if os.path.exists(cache):
        try:
            c = pickle.load(open(cache, "rb"))
            if c.get("mt") == mt:
                return c["r"], c["jt"]
        except Exception:  # noqa: BLE001
            pass
    r = nk2.prep(pd.read_csv(results_csv, dtype={"race_id": str}, usecols=COLS))
    jt = nk2.jockey_table(r)
    pickle.dump({"mt": mt, "r": r, "jt": jt}, open(cache, "wb"))
    return r, jt


def _models():
    import json
    meta = json.load(open(os.path.join(HERE, "nk2_models", "meta.json"), encoding="utf-8"))
    ms = {y: (np.array(v["coef"]), v["b"], lgb.Booster(model_file=os.path.join(HERE, "nk2_models", f"{y}.txt")))
          for y, v in meta["models"].items()}
    return meta, ms


def predict(df, day, results_csv, today_rows=None):
    r, jt = _hist(results_csv)
    e = df[df["odds_win"] > 0].copy()
    if e.empty:
        return pd.DataFrame()
    t = pd.DataFrame({
        "race_id": e["race_id"].astype(str), "race_date": day, "track_code": pd.to_numeric(e["track_code"]),
        "race_no": e["race_number"].astype(int), "distance": e["distance"], "head_count": e["field_size"],
        "finish": np.nan, "waku": e["waku"], "umaban": e["umaban"].astype(int), "horse": e["horse"], "jockey": e["jockey"],
        "odds": e["odds_win"], "horse_weight": e["horse_weight"], "weight_diff": e["weight_diff"], "c1": np.nan, "c4": np.nan})
    # 終わったレースの着順・コーナー位置(当日の馬場の偏りと、その馬の今日の走りの記録に使う)
    if today_rows:
        tr = pd.DataFrame(today_rows)
        tr["race_id"] = tr["race_id"].astype(str)
        t = t.drop(columns=["finish", "c1", "c4"]).merge(tr[["race_id", "umaban", "finish", "c1", "c4"]], on=["race_id", "umaban"], how="left")
    t = nk2.prep(t)
    h = r[r["horse"].isin(set(t["horse"])) & (r["date"] < pd.Timestamp(day))]
    f = nk2.make_feats(pd.concat([h, t], ignore_index=True), jt)
    f = f[f["date"] == pd.Timestamp(day)].copy()
    f = f.merge(e[["race_id", "umaban", "pred_win_norm", "pred_top3_norm"]].assign(race_id=e["race_id"].astype(str), umaban=e["umaban"].astype(int)),
                on=["race_id", "umaban"], how="left")
    f["mk"] = (1 / f["odds"]) / f.groupby("race_id")["odds"].transform(lambda o: (1 / o).sum())
    aw = f["pred_win_norm"].fillna(0)
    f["ai"] = aw / f.assign(a=aw).groupby("race_id")["a"].transform("sum").replace(0, np.nan)
    X = np.c_[nk2.lg(f["mk"]), nk2.lg(f["ai"].fillna(f["mk"])), nk2.lg(f["pred_top3_norm"].fillna(0.2).clip(1e-4, 0.999))]
    meta, ms = _models()
    for y, (coef, b, m) in ms.items():
        f["p_" + y] = 1 / (1 + np.exp(-(X @ coef + b + m.predict(f[nk2.NEW], raw_score=True))))
    # 12/14: 人気馬の信頼度・波乱度は、そろえる前の値(学習・確認と同じ形)と「オッズだけ」のロジスティックで比べる。
    #   前はオッズからハーヴィル式で出した3着内率と比べていて、ハーヴィル式は1番人気の2・3着を高く見すぎるので、人気馬がほぼ全部「危険」寄りになっていた
    f["raw_yt"] = f["p_yt"]
    a, bb = meta["mk"]["yt"]["a"], meta["mk"]["yt"]["b"]
    f["mk_yt"] = 1 / (1 + np.exp(-(a * nk2.lg(f["mk"]) + bb)))
    # レースの中で合計をそろえる(2着・3着は1頭ずつなので合計1、3着内は合計3)
    for y, tot in (("y2", 1), ("y3", 1), ("yt", 3)):
        f["p_" + y] = f["p_" + y] * tot / f.groupby("race_id")["p_" + y].transform("sum")
    return f[["race_id", "umaban", "p_y2", "p_y3", "p_yt", "raw_yt", "mk_yt", "h_c1r", "h_c4r", "h_front", "n_front_r", "jk_change", "jk_up",
              "runs_since_lay", "days", "tennyu", "dist_chg", "wt_vs_good", "cum_b_front", "cum_b_inner", "n_prev", "first_seen"]]
