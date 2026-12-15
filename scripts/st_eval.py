"""12/10: F持ち・ST予測・「スリアラが出たのに本番で行かない選手」をAIに入れて効くか確かめる。
ST予測AI: 展示のデータがある2025年で学習(2025年は前半・後半で当て合い)、2026年に当てはめ
展示後AIの上乗せ(post2): 2025年1〜11月で学習、2025年12月で止めどころ、2026年(学習に使っていない年)で確認
選手のくせ(過去のその日より前だけで計算):
  rg_gap   : 本番ST − スタ展ST の平均(本番でどれだけ遅れるか)
  rg_alert : スリアラ(展示タイムが1つ内側より0.10以上速い)が出たときの「本番ST − その選手の平均ST」の平均
"""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from features import PRE, POST_T, KEY
from flying import add_flying
import train_post as TP

TG = ["win", "top2", "top3"]; KK = {"win": 1, "top2": 2, "top3": 3}
STF = ["ex_st", "ex_st_rk", "ex_st_dev", "r_st_v", "f_now", "f_days", "ex_course", "boat", "cls_n", "jcd", "tenji_dev", "st_in1", "tj_in1", "slit_tj", "rg_gap", "rg_gap_n", "rg_alert", "rg_alert_n", "age"]
NEW_F = ["f_now", "f_days"]
NEW_S = ["st_pred", "st_pred_rk", "st_pred_dev", "st_pred_in1"]
NEW_A = ["rg_gap", "rg_alert", "rg_alert_x"]
NEW_K = ["kd_rate", "kd_rank", "kd_gap", "kd_day", "kd_cran"]   # 12/11: 勝負駆け(scripts/kakedashi.py)
from kimarite_rate import NEW_KIM, attach_hist   # 12/14: 決まり手(逃げ率・捲られ率・差され率・まくり率など)


def prior_mean(df, val, mask, name, k=5.0):
    """選手ごとに、その日より前の val の平均(mask の行だけ)。k件ぶん全体平均に寄せる"""
    d = df.loc[mask & df[val].notna(), ["toban", "date", val]]
    g = d.groupby(["toban", "date"])[val].agg(["sum", "count"]).reset_index().sort_values(["toban", "date"])
    g["cs"] = g.groupby("toban")["sum"].cumsum() - g["sum"]; g["cn"] = g.groupby("toban")["count"].cumsum() - g["count"]
    mu = d[val].mean()
    x = df[["toban", "date"]].reset_index().sort_values("date")
    g = g.sort_values("date")
    m = pd.merge_asof(x, g[["toban", "date", "cs", "cn", "sum", "count"]].rename(columns={"date": "d0"}), left_on="date", right_on="d0", by="toban", direction="backward")
    same = m["d0"] == m["date"]
    cs = np.where(same, m["cs"], m["cs"] + m["sum"]); cn = np.where(same, m["cn"], m["cn"] + m["count"])
    cs = np.nan_to_num(cs); cn = np.nan_to_num(cn)
    m[name] = (cs + k * mu) / (cn + k); m[name + "_n"] = cn
    return m.set_index("index")[[name, name + "_n"]].reindex(df.index)


def main():
    f = TP.load(); f["ym"] = f["date"].astype(str).str[:6]
    if os.path.exists("data/kakedashi_all.parquet"):
        Kd = pd.read_parquet("data/kakedashi_all.parquet")
        for c in ["date", "jcd", "rno", "boat"]: Kd[c] = Kd[c].astype(int)
        f["_d"], f["_j"] = f["date"].astype(int), f["jcd"].astype(int)
        f = f.merge(Kd.drop(columns=["toban", "meet", "d"]).rename(columns={"date": "_d", "jcd": "_j"}), on=["_d", "_j", "rno", "boat"], how="left").drop(columns=["_d", "_j"])
        f["kd_gap_last"] = f["kd_gap"] * f["kd_last"]
    f = add_flying(f, pd.read_csv("data/flying.csv"))
    f["toban"] = f["toban"].astype(float)
    if "--kim" in sys.argv:
        f = attach_hist(f)
    f["gap"] = f["st"] - f["ex_st"]; f["dev"] = f["st"] - f["r_st_v"]
    f[["rg_gap", "rg_gap_n"]] = prior_mean(f, "gap", f["st"].notna(), "rg_gap").values
    f[["rg_alert", "rg_alert_n"]] = prior_mean(f, "dev", f["slit_tj"] == 1, "rg_alert", k=8).values
    f["rg_alert_x"] = f["rg_alert"] * f["slit_tj"].fillna(0)
    # ST予測AI
    # 展示のデータは2025年から。2025年は前半・後半で互いに当て合い(自分の学習に使っていない予測)、2026年は2025年全部で学習したもので予測
    PS = dict(objective="l1", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
    ok = f.st.notna(); h1 = f.date < 20250701; y25 = f.date < 20260101
    f["st_pred"] = np.nan
    for a, b in ((h1 & y25, ~h1 & y25), (~h1 & y25, h1 & y25)):
        m0 = lgb.train(PS, lgb.Dataset(f.loc[a & ok, STF], f.loc[a & ok, "st"]), 600); f.loc[b, "st_pred"] = m0.predict(f.loc[b, STF])
    ms = lgb.train(PS, lgb.Dataset(f.loc[y25 & ok, STF], f.loc[y25 & ok, "st"]), 600)
    f.loc[~y25, "st_pred"] = ms.predict(f.loc[~y25, STF])
    te = f[(f.date >= 20260101) & f.st.notna()]
    print("ST予測(2026年) 外れの平均(秒): 選手の平均STだけ", round((te.st - te.r_st_v).abs().mean(), 4),
          "スタ展ST+選手のずれ", round((te.st - (te.ex_st + te.rg_gap)).abs().mean(), 4), "ST予測AI", round((te.st - te.st_pred).abs().mean(), 4))
    for c, nm in ((0, "F持ちなし"), (1, "F1"), (2, "F2以上")):
        s = te[te.f_now_c == c]; print(f"  {nm}: 実際 {s.st.mean():.3f} 予測 {s.st_pred.mean():.3f} 外れ {(s.st - s.st_pred).abs().mean():.4f} ({len(s)}件)")
    g = f.groupby(KEY)["st_pred"]; f["st_pred_rk"] = g.rank(method="min"); f["st_pred_dev"] = f["st_pred"] - g.transform("mean")
    c = f["ex_course"].where(f["ex_course"].notna(), f["boat"])
    nb = f[KEY].assign(_c=c + 1, _sp=f.st_pred)   # 1つ内側の艇の予測ST
    f["_c"] = c; f = f.merge(nb.drop_duplicates(KEY + ["_c"]), on=KEY + ["_c"], how="left"); f["st_pred_in1"] = f["st_pred"] - f["_sp"]; f = f.drop(columns=["_c", "_sp"])
    ms.save_model("models/st_pred.txt"); json.dump(STF, open("models/st_pred_feats.json", "w"))
    # 展示後AIの上乗せ
    f = f[f.finish.notna()].copy(); f["val"] = -f["sum_dev"]
    pm = lgb.Booster(model_file="models/pre_win.txt"); f["pre"] = pm.predict(f[PRE]); f["pre"] = f["pre"] / f.groupby(KEY)["pre"].transform("sum")
    f = TP.add_racer_monthly(f); f = TP.add_ext(f, ext=None)
    base = json.load(open("models/post2_feats.json"))
    tr = f[f.ym < "202512"]; va = f[f.ym == "202512"]; te = f[f.ym >= "202601"].copy()
    BM = {tg: lgb.Booster(model_file=f"models/post_{tg}.txt") for tg in TG}
    B = {}
    for nm, d in (("tr", tr), ("va", va), ("te", te)): B[nm] = {tg: BM[tg].predict(d[PRE + POST_T], raw_score=True) for tg in TG}
    res = {}; IT = {}
    VARS = (("今のAI", base), ("+F持ち", base + NEW_F), ("+F持ち+ST予測", base + NEW_F + NEW_S), ("+F持ち+ST予測+行かない選手", base + NEW_F + NEW_S + NEW_A))
    if "--kim" in sys.argv:
        base = [c for c in base if c not in NEW_KIM]; VARS = (("今のAI", base), ("+決まり手", base + NEW_KIM))
    if "--kd" in sys.argv:
        base = [c for c in base if c not in NEW_K]; VARS = (("今のAI", base), ("+勝負駆け(今節の得点率)", base + NEW_K))
    if "--kuse" in sys.argv:   # 12/14: 選手ごとのタイムのくせ(展示・一周・まわり足・直線・新加速・sum)。/tmp/kuse.parquet(前日までの値)
        KU = pd.read_parquet("/tmp/kuse_feat.parquet"); NEW_U = [c for c in KU.columns if c not in ("date", "jcd", "rno", "boat")]
        def _j(d):
            k = pd.DataFrame({"date": d["date"].values, "jcd": d["jcd"].astype(int).values.astype("int16"), "rno": d["rno"].values.astype("int16"), "boat": d["boat"].values.astype("int16")})
            x = k.merge(KU, on=["date", "jcd", "rno", "boat"], how="left")
            for c in NEW_U: d[c] = x[c].values
            return d
        tr, va, te = _j(tr), _j(va), _j(te)
        base = [c for c in json.load(open("models/post2_feats.json")) if c not in NEW_U]; VARS = (("今のAI", base), ("+タイムのくせ", base + NEW_U))
    if "--mpure" in sys.argv:   # 12/15: 新しいモーター素質指数(選手の力・相性を抜き、直近重視)。scripts/motor_pure.py → /tmp/mpure_feat.parquet
        MPF = pd.read_parquet("/tmp/mpure_feat.parquet"); NEW_M = [c for c in MPF.columns if c not in ("date", "jcd", "rno", "boat")]
        def _m(d):
            k = pd.DataFrame({"date": d["date"].values, "jcd": d["jcd"].astype(int).values.astype("int16"), "rno": d["rno"].values.astype("int16"), "boat": d["boat"].values.astype("int16")})
            x = k.merge(MPF, on=["date", "jcd", "rno", "boat"], how="left")
            for c in NEW_M: d[c] = x[c].values
            return d
        tr, va, te = _m(tr), _m(va), _m(te); f = _m(f)
        base = [c for c in json.load(open("models/post2_feats.json")) if c not in NEW_M]
        VARS = (("今のAI", base), ("+新モーター指数", base + NEW_M))
    if "--sum2" in sys.argv:   # 12/15: 新しいsum(展示を重く見る重み)。--kim --mpure と一緒に使う(今のAIの特徴量をそろえるため)
        from features import add_sum2
        tr, va, te = add_sum2(tr), add_sum2(va), add_sum2(te); f = add_sum2(f)
        NEW_S2 = ["sum2_dev", "sum2_rk"]
        base = [c for c in json.load(open("models/post2_feats.json")) if c not in NEW_S2]
        VARS = (("今のAI", base), ("+新sum", base + NEW_S2))
    for name, feats in VARS:
        out = {}; IT[name] = {}
        for tg in TG:
            m = lgb.train(TP.P, lgb.Dataset(tr[feats], tr[tg], init_score=B["tr"][tg]), 3000, valid_sets=[lgb.Dataset(va[feats], va[tg], init_score=B["va"][tg])], callbacks=[lgb.early_stopping(100, verbose=False)])
            IT[name][tg] = m.best_iteration
            z = B["te"][tg] + m.predict(te[feats], num_iteration=m.best_iteration, raw_score=True); p = 1 / (1 + np.exp(-z))
            if tg == "win": p = p ** 1.03
            p = pd.Series(p, index=te.index); p = p / p.groupby([te[k] for k in KEY]).transform("sum") * KK[tg]
            y = te[tg].values; pc = np.clip(p.values, 1e-6, 1 - 1e-6)
            out[tg] = -np.log(pc[y == 1]).mean() if tg == "win" else -(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean()
            te["p_" + name + ("" if tg == "win" else "_" + tg)] = p.values
        res[name] = out; print(name, {k: round(v, 4) for k, v in out.items()}, flush=True)
    te.to_parquet("data/st_eval.parquet")
    if "--save" in sys.argv:   # 本番用: 全期間で作り直して保存
        name, feats = VARS[-1]
        for tg in TG:
            b = BM[tg].predict(f[PRE + POST_T], raw_score=True)
            mf = lgb.train(TP.P, lgb.Dataset(f[feats], f[tg], init_score=b), max(IT[name][tg], 20)); mf.save_model(f"models/post2_{tg}.txt")
        json.dump(feats, open("models/post2_feats.json", "w"))
        print("保存しました", IT[name])


def snapshot():
    """本番用の選手データ: F(snap/flying.csv)と、選手ごとの本番STのくせ(snap/racer_st.csv)。ST予測AIも全期間で作り直す"""
    f = TP.load(); f = add_flying(f, pd.read_csv("data/flying.csv")); f["toban"] = f["toban"].astype(float)
    fl = pd.read_csv("data/flying.csv"); fl[fl.kind == "F"].to_csv("snap/flying.csv", index=False)
    f["gap"] = f["st"] - f["ex_st"]; f["dev"] = f["st"] - f["r_st_v"]
    last = f.date.max() + 1
    x = pd.DataFrame({"toban": f.toban.dropna().unique()}); x["date"] = last
    y = pd.concat([f[["toban", "date", "gap", "dev", "slit_tj", "st"]], x], ignore_index=True)
    y[["rg_gap", "rg_gap_n"]] = prior_mean(y, "gap", y["st"].notna(), "rg_gap").values
    y[["rg_alert", "rg_alert_n"]] = prior_mean(y, "dev", y["slit_tj"] == 1, "rg_alert", k=8).values
    s = y[y.date == last][["toban", "rg_gap", "rg_gap_n", "rg_alert", "rg_alert_n"]].round(4); s.to_csv("snap/racer_st.csv", index=False)
    f[["rg_gap", "rg_gap_n"]] = prior_mean(f, "gap", f["st"].notna(), "rg_gap").values
    f[["rg_alert", "rg_alert_n"]] = prior_mean(f, "dev", f["slit_tj"] == 1, "rg_alert", k=8).values
    PS = dict(objective="l1", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
    ok = f.st.notna(); ms = lgb.train(PS, lgb.Dataset(f.loc[ok, STF], f.loc[ok, "st"]), 600); ms.save_model("models/st_pred.txt"); json.dump(STF, open("models/st_pred_feats.json", "w"))
    print("snapshot", len(s), "F", (fl.kind == "F").sum())


if __name__ == "__main__":
    snapshot() if "--snap" in sys.argv else main()
