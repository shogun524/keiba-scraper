"""場ごとの補正(12/9)。AIの数字が場によってずれるのを直す。どれも「学習に使っていない年」の予想で、前半で補正を決め後半で確かめる。
  1着率(展示前・展示後): 場×コースごとに、レースの中で掛ける倍率(対数で a)。1号艇の1着率・イン飛び・2〜6号艇の1着率がこれで直る
  展開AI: 場×決まり手(逃げ・差し・まくり・まくり差し・抜き)ごとの倍率
  万舟率・中央値: 場ごとのずれ(万舟率は対数オッズで足す、中央値は倍率)
大きく動かしすぎないように、0に寄せる力(L2)をかけてある。出力 models/calib_venue.json
"""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(__file__))
from features import PRE, POST_T, KEY

LAM = 20.0


def fit_offsets(df, pcol, gcol, ncat, lam=LAM):
    """df: 1行=1艇(rid, g=場×コースの番号, p, y)。レースの中で p*exp(a_g) を正規化した対数損失 + lam*|a|^2/件数 を最小に"""
    rid = df["rid"].values; g = df[gcol].values; lp = np.log(np.clip(df[pcol].values, 1e-6, 1)); y = df["y"].values
    _, inv = np.unique(rid, return_inverse=True); R = inv.max() + 1; N = len(np.unique(rid[y == 1]))
    def obj(a):
        z = lp + a[g]; m = np.zeros(R); np.maximum.at(m, inv, z); e = np.exp(z - m[inv]); s = np.zeros(R); np.add.at(s, inv, e)
        p = e / s[inv]
        ll = -(np.log(p[y == 1])).sum() / N + lam * (a ** 2).sum() / N
        gr = np.zeros(ncat); np.add.at(gr, g, p); np.add.at(gr, g[y == 1], -1); gr = gr / N + 2 * lam * a / N
        return ll, gr
    r = minimize(obj, np.zeros(ncat), jac=True, method="L-BFGS-B")
    return r.x


def apply_off(df, pcol, gcol, a):
    z = np.log(np.clip(df[pcol], 1e-6, 1)) + a[df[gcol].values]
    e = np.exp(z - z.groupby(df["rid"]).transform("max")); return e / e.groupby(df["rid"]).transform("sum")


def ll(df, pcol):
    return -np.log(np.clip(df.loc[df.y == 1, pcol], 1e-9, 1)).mean()


def main():
    OUT = {}
    # ---- 1着率: 展示後(train_post と同じ作り方で、2025年で学習したモデルの2026年の予想) ----
    import train_post as TP
    f = TP.load(); f["ym"] = f["date"].astype(str).str[:6]; f = f[f.finish.notna()].copy(); f["val"] = -f["sum_dev"]
    pm = lgb.Booster(model_file="models/pre_win.txt"); f["pre"] = pm.predict(f[PRE]); f["pre"] = f["pre"] / f.groupby(KEY)["pre"].transform("sum")
    f["base_win"] = lgb.Booster(model_file="models/post_win.txt").predict(f[PRE + POST_T], raw_score=True)
    f = TP.add_racer_monthly(f); f = TP.add_ext(f)
    feats = json.load(open("models/post2_feats.json"))
    tr = f[f.ym < "202512"]; va = f[f.ym == "202512"]; te = f[f.ym >= "202601"].copy()
    m = lgb.train(TP.P, lgb.Dataset(tr[feats], tr["win"], init_score=tr["base_win"]), 3000,
                  valid_sets=[lgb.Dataset(va[feats], va["win"], init_score=va["base_win"])], callbacks=[lgb.early_stopping(100, verbose=False)])
    te["post"] = 1 / (1 + np.exp(-(m.predict(te[feats], num_iteration=m.best_iteration, raw_score=True) + te["base_win"])))
    te["post"] = te["post"] / te.groupby(KEY)["post"].transform("sum")
    te["rid"] = te.groupby(KEY).ngroup(); te["y"] = te["win"]
    te["jc"] = te["jcd"].astype(int); te["c"] = te["ex_course"].where(te["ex_course"].notna(), te["boat"]).astype(int)
    te["g"] = (te["jc"] - 1) * 6 + (te["c"] - 1); te["gb"] = (te["jc"] - 1) * 6 + (te["boat"].astype(int) - 1)
    h1 = te[te.ym < "202607"]; h2 = te[te.ym >= "202607"].copy()
    print("2026年 前半", h1.rid.nunique(), "レース / 後半", h2.rid.nunique(), "レース")
    for nm, pc, gc in (("展示前", "pre", "gb"), ("展示後", "post", "g")):
        a = fit_offsets(h1, pc, gc, 24 * 6); h2["q"] = apply_off(h2, pc, gc, a)
        print(f"[1着率 {nm}] 後半の対数損失 補正なし {ll(h2, pc):.4f} → 補正あり {ll(h2, 'q'):.4f}")
        for b in range(1, 7):
            s = h2[h2.boat == b]; print(f"   {b}号艇 実際{s.y.mean():.3f} 補正なし{s[pc].mean():.3f} 補正あり{s.q.mean():.3f}", end="")
        print()
        aa = fit_offsets(te, pc, gc, 24 * 6)   # 本番用は2026年全部で
        OUT["win_" + ("pre" if pc == "pre" else "post")] = {str(j): [round(float(x), 4) for x in aa[(j - 1) * 6:(j - 1) * 6 + 6]] for j in range(1, 25)}
        OUT["win_" + ("pre" if pc == "pre" else "post") + "_gain"] = [round(ll(h2, pc), 4), round(ll(h2, "q"), 4)]
    # ---- 展開AI: 場×決まり手 ----
    import kimarite_ai as KA
    g = KA.load(); KF = json.load(open("models/kim_feats.json")); te2 = g[g.ym.str[:4] == "2026"].copy()
    for nm in ("pre", "post"):
        sel = te2 if nm == "pre" else te2[te2.ex_st.notna()]
        Z = lgb.Booster(model_file=f"models/kim_{nm}.txt").predict(sel[KF[nm]])[:, 1:]
        key = sel[KEY].astype(str).agg("_".join, axis=1)
        W = pd.DataFrame(Z, index=sel.index, columns=KA.NAMES); W = W.div(W.sum(1).groupby(key).transform("sum"), axis=0)
        Rk = W.groupby([sel[k] for k in KEY]).sum()
        act = sel[sel.y > 0].drop_duplicates(KEY).set_index(KEY)["y"]; Rk = Rk.join(act.rename("act"), how="inner").reset_index()
        Rk["jc"] = Rk["jcd"].astype(int); Rk["ym"] = Rk["date"].astype(str).str[:6]
        # レース単位で、決まり手5つを「艇」に見立てて同じ当てはめ
        L = Rk.melt(id_vars=KEY + ["jc", "ym", "act"], value_vars=KA.NAMES, var_name="k", value_name="p")
        L["ki"] = L["k"].map({k: i for i, k in enumerate(KA.NAMES)}); L["y"] = (L["ki"] + 1 == L["act"]).astype(int)
        L["rid"] = L.groupby(KEY).ngroup(); L["g"] = (L["jc"] - 1) * 5 + L["ki"]
        a1, b1 = L[L.ym < "202607"], L[L.ym >= "202607"].copy()
        a = fit_offsets(a1, "p", "g", 24 * 5); b1["q"] = apply_off(b1, "p", "g", a)
        print(f"[展開AI {nm}] 後半の対数損失 補正なし {ll(b1, 'p'):.4f} → 補正あり {ll(b1, 'q'):.4f}")
        aa = fit_offsets(L, "p", "g", 24 * 5)
        OUT["kim_" + nm] = {str(j): [round(float(x), 4) for x in aa[(j - 1) * 5:(j - 1) * 5 + 5]] for j in range(1, 25)}
        OUT["kim_" + nm + "_gain"] = [round(ll(b1, "p"), 4), round(ll(b1, "q"), 4)]
    # ---- 万舟率・中央値: 場ごと(2025年で決めて2026年で確かめる) ----
    import manshu as MS
    ff = pd.read_parquet("data/feat.parquet", columns=list(set(PRE + KEY + ["finish", "cls_n", "dist"])))
    ff = ff[ff.date.astype(str) >= "20250101"]; ff["jcd"] = ff["jcd"].astype("category")
    ff["p"] = pm.predict(ff[PRE]); ff["p"] = ff["p"] / ff.groupby(KEY)["p"].transform("sum"); ff["jcd"] = ff["jcd"].astype(int)
    Rr = MS.race_feats(ff, "p"); pay = pd.read_csv("data/payout.csv"); st = pay[pay.bet == "st"].groupby(KEY)["yen"].max().reset_index()
    Rr = Rr.merge(st, on=KEY, how="inner"); Rr["man"] = (Rr.yen >= 10000).astype(int); Rr["yr"] = Rr.date.astype(str).str[:4]
    cal = json.load(open("models/manshu_cal.json"))
    Rr["pm"] = np.interp(lgb.Booster(model_file="models/manshu_cls.txt").predict(Rr[MS.RF]), cal["x"], cal["y"])
    Rr["pq"] = np.exp(lgb.Booster(model_file="models/manshu_q50.txt").predict(Rr[MS.RF]))
    lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    a25, a26 = Rr[Rr.yr == "2025"], Rr[Rr.yr == "2026"].copy()
    from scipy.optimize import minimize_scalar
    man_off, q_off = {}, {}
    for j, gg in a25.groupby("jcd"):
        n = len(gg)
        o = minimize_scalar(lambda s: -(gg.man * np.log(1 / (1 + np.exp(-(lo(gg.pm) + s)))) + (1 - gg.man) * np.log(1 - 1 / (1 + np.exp(-(lo(gg.pm) + s))))).mean() + 5 * s * s / n,
                            bounds=(-2, 2), method="bounded").x
        man_off[int(j)] = float(o)
        r = np.log(gg.yen) - np.log(gg.pq); q_off[int(j)] = float(np.median(r) * n / (n + 50))
    a26["pm2"] = 1 / (1 + np.exp(-(lo(a26.pm) + a26.jcd.map(man_off).fillna(0))))
    a26["pq2"] = a26.pq * np.exp(a26.jcd.map(q_off).fillna(0))
    bll = lambda p: -(a26.man * np.log(p) + (1 - a26.man) * np.log(1 - p)).mean()
    print(f"[万舟率] 2026 対数損失 補正なし {bll(a26.pm):.4f} → 補正あり {bll(a26.pm2):.4f}")
    by = a26.groupby("jcd").apply(lambda d: pd.Series(dict(n=len(d), 実際=d.man.mean(), 補正なし=d.pm.mean(), 補正あり=d.pm2.mean(),
                                                         中央値以下_なし=(d.yen <= d.pq).mean(), 中央値以下_あり=(d.yen <= d.pq2).mean())))
    print("  場ごとの「実際との差」の平均(小さいほど良い): 万舟率", round((by.補正なし - by.実際).abs().mean(), 3), "→", round((by.補正あり - by.実際).abs().mean(), 3),
          " / 中央値(実際が中央値以下の割合と0.5の差)", round((by.中央値以下_なし - .5).abs().mean(), 3), "→", round((by.中央値以下_あり - .5).abs().mean(), 3))
    # 本番は2025〜26年で決め直す
    for j, gg in Rr.groupby("jcd"):
        n = len(gg)
        man_off[int(j)] = float(minimize_scalar(lambda s: -(gg.man * np.log(1 / (1 + np.exp(-(lo(gg.pm) + s)))) + (1 - gg.man) * np.log(1 - 1 / (1 + np.exp(-(lo(gg.pm) + s))))).mean() + 5 * s * s / n, bounds=(-2, 2), method="bounded").x)
        q_off[int(j)] = float(np.median(np.log(gg.yen) - np.log(gg.pq)) * n / (n + 50))
    OUT["man"] = {str(k): round(v, 4) for k, v in man_off.items()}; OUT["q50"] = {str(k): round(v, 4) for k, v in q_off.items()}
    json.dump(OUT, open("models/calib_venue.json", "w"), ensure_ascii=False)
    print("saved")


if __name__ == "__main__":
    main()
