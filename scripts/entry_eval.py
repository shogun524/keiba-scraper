"""進入が変わったときの予想の出し直し(12/9)。
2026年のうち「スタート展示の進入」と「本番の進入」が違ったレースで、
  (0) 展示の進入のままの予想
  (A) 進入を本番のものに置きかえてAIを計算し直した予想(コースに関わる材料: ex_course・ex_course_diff・スリット・場×コースの成績・場の補正 を作り直す)
  (B) 簡単な補正: 1着率などに「場×コースの率」の比をかけるだけ(係数は前半で決める)
を比べる。AIは2025年11月までで学習(2026年は学習に使っていない)。
"""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from features import PRE, POST_T, KEY
from slit import add_slit, SLIT
import train_post as TP

TG = ["win", "top2", "top3"]; KK = {"win": 1, "top2": 2, "top3": 3}


def ll_race(df, col, tg):
    """着順の当たり具合(1着率は対数損失、2連対・3連対は2値の対数損失)"""
    p = np.clip(df[col].values, 1e-6, 1 - 1e-6); y = df[tg].values
    if tg == "win": return -np.log(p[y == 1]).mean()
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()


def main():
    f = TP.load(); f["ym"] = f["date"].astype(str).str[:6]; f = f[f.finish.notna()].copy(); f["val"] = -f["sum_dev"]
    pm = lgb.Booster(model_file="models/pre_win.txt"); f["pre"] = pm.predict(f[PRE]); f["pre"] = f["pre"] / f.groupby(KEY)["pre"].transform("sum")
    f = TP.add_racer_monthly(f)
    p0 = f[f.ym < "202601"].copy(); p0["_c"] = p0["ex_course"].where(p0["ex_course"].notna(), p0["boat"])
    p0["_mae"] = p0.groupby(KEY)["ex_course"].transform(lambda x: bool(((x.notna()) & (x != p0.loc[x.index, "boat"])).any()))
    ext = TP.ext_stats(p0)  # テストの年は2025年までの成績で固定
    f = TP.add_ext(f, ext=None)
    feats = json.load(open("models/post2_feats.json"))
    tr = f[f.ym < "202512"]; va = f[f.ym == "202512"]
    te = f[f.ym >= "202601"].copy()
    te = TP.add_ext(te.drop(columns=[c for c in TP.EXT + ["_vc", "_c", "_mae"] if c in te]), ext=ext)
    BM = {tg: lgb.Booster(model_file=f"models/post_{tg}.txt") for tg in TG}
    CV = json.load(open("models/calib_venue.json"))["win_post"]
    M2 = {}
    for tg in TG:
        b_tr = BM[tg].predict(tr[PRE + POST_T], raw_score=True); b_va = BM[tg].predict(va[PRE + POST_T], raw_score=True)
        M2[tg] = lgb.train(TP.P, lgb.Dataset(tr[feats], tr[tg], init_score=b_tr), 3000,
                           valid_sets=[lgb.Dataset(va[feats], va[tg], init_score=b_va)], callbacks=[lgb.early_stopping(100, verbose=False)])
        print(tg, "学習", M2[tg].best_iteration, flush=True)

    def run(d):
        d = d.copy()
        for tg in TG:
            z = BM[tg].predict(d[PRE + POST_T], raw_score=True) + M2[tg].predict(d[feats], num_iteration=M2[tg].best_iteration, raw_score=True)
            d["q_" + tg] = 1 / (1 + np.exp(-z))
        d["q_win"] = d["q_win"] ** 1.03
        for tg in TG: d["q_" + tg] = d["q_" + tg] / d.groupby(KEY)["q_" + tg].transform("sum") * KK[tg]
        c = d["ex_course"].where(d["ex_course"].notna(), d["boat"]).astype(int).clip(1, 6)
        a = np.array([CV.get(str(int(j)), [0] * 6)[cc - 1] for j, cc in zip(d["jcd"].astype(int), c)])
        w = d["q_win"] * np.exp(a); d["q_win"] = w / w.groupby([d[k] for k in KEY]).transform("sum")
        return d

    g = te.groupby(KEY)
    chg = g.apply(lambda x: bool((x.course.notna() & x.ex_course.notna() & (x.course != x.ex_course)).any())).rename("chg")
    ok = g.apply(lambda x: bool(x.course.notna().all() and x.ex_course.notna().all() and len(x) == 6 and set(x.course.astype(int)) == set(range(1, 7)))).rename("ok")
    te = te.merge(chg.reset_index(), on=KEY).merge(ok.reset_index(), on=KEY)
    te = te[te.ok]
    O = run(te)
    alt = te.copy(); alt["ex_course"] = alt["course"]; alt["ex_course_diff"] = alt["ex_course"] - alt["boat"]
    alt = add_slit(alt.drop(columns=SLIT))
    alt = TP.add_ext(alt.drop(columns=[c for c in TP.EXT + ["_vc", "_c", "_mae"] if c in alt]), ext=ext)
    A = run(alt)
    cols = KEY + ["boat", "jcd_c", "ym", "chg", "ex_course", "course"] + TG
    O["jcd_c"] = O["jcd"].astype(int); A["jcd_c"] = A["jcd"].astype(int)
    R = O[cols + ["q_" + t for t in TG]].merge(A[KEY + ["boat"] + ["q_" + t for t in TG]].rename(columns={"q_" + t: "a_" + t for t in TG}), on=KEY + ["boat"])
    R.to_parquet("data/entry_eval.parquet")
    for nm, s in (("進入が変わったレース", R[R.chg]), ("変わらなかったレース", R[~R.chg])):
        print(f"\n[{nm}] {s.groupby(KEY).ngroups}レース")
        for tg in TG:
            print(f"  {tg}: 展示の進入のまま {ll_race(s, 'q_' + tg, tg):.4f} → 本番の進入で計算し直し {ll_race(s, 'a_' + tg, tg):.4f}")


if __name__ == "__main__":
    main()
