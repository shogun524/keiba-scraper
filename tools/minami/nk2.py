"""
南関東AI 第2版(12/14): オッズ(市場)とAI(v3)に、まだ入っていなかった要素を足して 2着・3着・3着内 を出す。

足した要素(どれも「そのレースより前に分かること」だけ):
  乗り替わり(と、乗り替わった先の騎手の勝率の上げ下げ) / 休み明けからの出走数(叩き2戦目など) / 前走からの日数 /
  距離変更 / 転入初戦(前走が南関東以外) / 南関東での出走数 / 脚質(過去5走の1角・4角の位置、逃げた割合) /
  レース内の逃げ候補の数と脚質の順位 / 好走時の馬体重との差・馬体重の増減 /
  当日の馬場の偏り(同じ日・同じ場の前のレースで、3着内の馬が前にいたか・内の馬番だったか) と、その馬の脚質・馬番との掛け合わせ

確かめ方: 2024〜25年で学習、2026年(学習に使っていない約3万頭)で 市場だけ・市場+AI と比べる(train.py)。
  1着は市場より良くならなかったので、1着率は今のまま(オッズとAIの合成)。2着・3着・3着内だけこのモデルで出す。
"""
import numpy as np
import pandas as pd

NK = {42, 43, 44, 45}
NEW = ["jk_change", "jk_up", "tennyu", "first_seen", "nk_starts", "runs_since_lay", "days", "dist_chg", "h_c1r", "h_c4r",
       "h_front", "n_front_r", "style_rk", "wt_vs_good", "weight_diff", "cum_b_front", "cum_b_inner", "n_prev",
       "bias_front_x", "bias_inner_x", "umr", "head_count"]
NUM = ["finish", "odds", "horse_weight", "weight_diff", "c1", "c4", "head_count", "waku", "umaban", "distance", "race_no",
       "popularity", "track_code"]


def jk_key(s):
    return s.fillna("").astype(str).str.replace(r"[▲△☆★◇.．・ 　]", "", regex=True).str[:3]


def prep(r: pd.DataFrame) -> pd.DataFrame:
    r = r.copy()
    for c in NUM:
        if c in r.columns:
            r[c] = pd.to_numeric(r[c], errors="coerce")
    r["date"] = pd.to_datetime(r["race_date"])
    r["race_id"] = r["race_id"].astype(str)
    r["jk"] = jk_key(r["jockey"])
    return r


def jockey_table(r: pd.DataFrame) -> pd.DataFrame:
    """騎手ごとの、その日より前までの勝率(1勝・15騎乗ぶんの事前分布で縮める)"""
    d = r[r["finish"].notna()]
    jd = d.groupby(["jk", "date"]).agg(n=("finish", "size"), w=("finish", lambda s: (s == 1).sum())).reset_index().sort_values("date")
    jd["cn"] = jd.groupby("jk")["n"].cumsum() - jd["n"]
    jd["cw"] = jd.groupby("jk")["w"].cumsum() - jd["w"]
    jd["jwr"] = (jd["cw"] + 1) / (jd["cn"] + 15)
    # その日に乗っていなくても引けるように、最後の値を次の日以降にも使う(merge_asof)
    return jd[["jk", "date", "jwr", "n", "w", "cn", "cw"]]


def jwr_at(keys: pd.Series, dates: pd.Series, jt: pd.DataFrame) -> np.ndarray:
    """騎手キーと日付ごとに、その日より前までの勝率。jt は jockey_table の結果"""
    t = jt.sort_values("date")[["jk", "date", "n", "w", "cn", "cw"]].rename(columns={"date": "jdate"})
    x = pd.DataFrame({"jk": keys.values, "date": dates.values, "i": np.arange(len(keys))}).sort_values("date")
    x = pd.merge_asof(x, t, left_on="date", right_on="jdate", by="jk", direction="backward")
    same = x["jdate"] == x["date"]
    cw = np.where(same, x["cw"], x["cw"] + x["w"])
    cn = np.where(same, x["cn"], x["cn"] + x["n"])
    v = (np.nan_to_num(cw) + 1) / (np.nan_to_num(cn) + 15)
    out = np.empty(len(keys)); out[x["i"].values] = v
    return out


def make_feats(r: pd.DataFrame, jt: pd.DataFrame) -> pd.DataFrame:
    """r: nar_results と同じ列(過去の結果+対象の行。対象は finish が空でもよい)。日付・レース・馬番の順に並べて特徴量を付ける"""
    r = r.sort_values(["date", "race_id", "umaban"]).reset_index(drop=True)
    r["nk"] = r["track_code"].isin(NK)
    r["c1r"] = r["c1"] / r["head_count"]
    r["c4r"] = r["c4"] / r["head_count"]
    g = r.groupby("horse", sort=False)
    r["prev_date"] = g["date"].shift(1)
    r["prev_track"] = g["track_code"].shift(1)
    r["prev_jk"] = g["jk"].shift(1)
    r["prev_dist"] = g["distance"].shift(1)
    r["days"] = (r["date"] - r["prev_date"]).dt.days
    r["layoff"] = r["days"].isna() | (r["days"] >= 60)
    r["lay_grp"] = g["layoff"].cumsum()
    r["runs_since_lay"] = r.groupby(["horse", "lay_grp"]).cumcount()
    r["jk_change"] = (r["prev_jk"].notna() & (r["jk"] != r["prev_jk"])).astype(int)
    r["tennyu"] = (r["nk"] & r["prev_track"].notna() & ~r["prev_track"].isin(NK)).astype(int)
    r["first_seen"] = r["prev_date"].isna().astype(int)
    r["nk_starts"] = g["nk"].cumsum() - r["nk"].astype(int)
    r["dist_chg"] = r["distance"] - r["prev_dist"]
    for c in ["c1r", "c4r"]:
        r["h_" + c] = g[c].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    r["h_front"] = g["c1r"].transform(lambda s: (s.shift(1) <= 0.15).astype(float).where(s.shift(1).notna()).rolling(5, min_periods=1).mean())
    r["_gw"] = r["horse_weight"].where(r["finish"] <= 3)
    r["good_w"] = g["_gw"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    r["wt_vs_good"] = r["horse_weight"] - r["good_w"]
    r["jwr"] = jwr_at(r["jk"], r["date"], jt)
    r["pjwr"] = np.where(r["prev_jk"].notna(), jwr_at(r["prev_jk"].fillna(""), r["date"], jt), np.nan)
    r["jk_up"] = r["jwr"] - r["pjwr"]
    r["n_front_r"] = r.groupby("race_id")["h_front"].transform(lambda s: (s >= 0.4).sum())
    r["style_rk"] = r.groupby("race_id")["h_c1r"].rank() / r["head_count"]
    r["umr"] = r["umaban"] / r["head_count"]
    done = r[r["finish"].notna()]
    if len(done):
        day = done.groupby(["race_date", "track_code", "race_no"]).apply(
            lambda x: pd.Series({"b_front": x[x["finish"] <= 3]["c4r"].mean() - x["c4r"].mean(),
                                 "b_inner": x[x["finish"] <= 3]["umr"].mean() - x["umr"].mean()})).reset_index()
    else:
        day = pd.DataFrame(columns=["race_date", "track_code", "race_no", "b_front", "b_inner"])
    # 対象のレース(結果がまだ無い)にも「その日の前のレース」の偏りを付ける
    keys = r[["race_date", "track_code", "race_no"]].drop_duplicates()
    day = keys.merge(day, on=["race_date", "track_code", "race_no"], how="left").sort_values(["race_date", "track_code", "race_no"])
    day["b_front"] = pd.to_numeric(day["b_front"], errors="coerce").astype(float)
    day["b_inner"] = pd.to_numeric(day["b_inner"], errors="coerce").astype(float)
    gg = day.groupby(["race_date", "track_code"])
    for c in ["b_front", "b_inner"]:
        day["cum_" + c] = gg[c].transform(lambda s: s.shift(1).expanding().mean())
    day["n_prev"] = gg["b_front"].transform(lambda s: s.shift(1).notna().cumsum())
    r = r.merge(day[["race_date", "track_code", "race_no", "cum_b_front", "cum_b_inner", "n_prev"]],
                on=["race_date", "track_code", "race_no"], how="left")
    r["bias_front_x"] = r["cum_b_front"] * (0.5 - r["h_c4r"])
    r["bias_inner_x"] = r["cum_b_inner"] * (0.5 - r["umr"])
    return r


def lg(x):
    x = np.clip(np.asarray(x, dtype=float), 1e-5, 1 - 1e-5)
    return np.log(x / (1 - x))
