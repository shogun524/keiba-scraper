"""
南関東(大井・船橋・浦和・川崎)だけのサイト(12/13)。JRA・香港と同じページ(ui_page.html)で出す。

  python tools/minami/build_site.py [--date YYYY-MM-DD] [--out docs/minami]

入力
  scraper/scraped_data/<日付>_racecards_raw_predictions.csv … 地方の予想(model/predict.py)。南関東4場だけ使う
  docs/odds_history/latest_<日付>.csv … 締切前に取ったオッズ(単勝・馬連・ワイド・3連単の人気上位300組)
出力
  <out>/aite_data.json, <out>/index.html
  <out>/results_<日付>.json … 終わったレースの着順と払戻(nar.netkeiba の結果ページ。1レース1回だけ取る)
出目の確率は JRA と同じ(1着率から、2着は^0.838・3着は^0.713 で割り引いたハービル式)。
1着率は オッズ込みの市場モデル(mm_win)があればそれ、なければ AI(p_win)。
"""
import argparse
import datetime
import json
import os
import sys
from zoneinfo import ZoneInfo

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
import aite_core  # noqa: E402

JST = ZoneInfo("Asia/Tokyo")
TRACKS = {"浦和": "42", "船橋": "43", "大井": "44", "川崎": "45"}
aite_core.TRACK_NAMES = {v: k for k, v in TRACKS.items()}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def to_jra(p: pd.DataFrame) -> pd.DataFrame:
    """地方の予想CSV → aite_core が読む列名(JRA の predictions.csv と同じ名前)"""
    d = pd.DataFrame({
        "race_id": p["race_id"].astype(str), "race_date": p["date"].astype(str),
        "track_code": p["track"].map(TRACKS), "race_number": _num(p["race_num"]).astype("Int64"),
        "race_name": p["race_name"].fillna("").astype(str), "post_time": p["post_time"].fillna("").astype(str),
        "distance": _num(p["distance"]), "surface": p["surface"].fillna("").astype(str).replace({"ダ": "ダート", "芝": "芝"}),
        "baba": p["baba_condition"].fillna("").astype(str), "race_class": p["grade"].fillna("").astype(str),
        "umaban": _num(p["馬番"]).astype("Int64"), "waku": _num(p["waku"]), "horse": p["horse_name"].astype(str),
        "jockey": p["jockey"].fillna("").astype(str), "sex": p["sei"], "age": _num(p["rei"]), "weight_carry": _num(p["kinryo"]),
        "odds_win": _num(p["odds"]), "market_rank": _num(p["ninki"]), "days_since_last": _num(p["days_since_last"]),
        "pred_win_norm": _num(p["p_win"]), "pred_top3_norm": _num(p["p_top3"]),
        "horse_weight": _num(p.get("mf_horse_weight")), "weight_diff": _num(p.get("mf_weight_diff")),
        "recent5_avg_finish": None, "recent5_top3rate": _num(p.get("mf_h5_top3_rate")),
        "career_starts": _num(p.get("mf_h_starts")), "career_winrate": _num(p.get("mf_h_win_rate")),
        "career_top3rate": _num(p.get("mf_h_top3_rate")), "dist_aptitude_top3rate": _num(p.get("mf_dist_top3_rate")),
        "jockey_winrate": _num(p.get("mf_jockey_win_rate")),
    })
    if "mm_win" in p.columns:
        d["mm_win"] = _num(p["mm_win"])
    d["field_size"] = d.groupby("race_id")["umaban"].transform("count")
    return d[d["umaban"].notna() & d["track_code"].notna()]


def load_odds(path):
    """latest_<日付>.csv → (3連単 {rid: {odds: {a-b-c: o}}}, 単勝 {rid: {馬番: o}}, extra)"""
    tan, win, extra = {}, {}, {"trio": {}, "uren": {}, "wide": {}}
    try:
        lt = pd.read_csv(path, dtype={"race_id": str, "combo": str})
    except (OSError, ValueError):
        return tan, win, extra
    for (rid, bet), g in lt.groupby(["race_id", "bet"]):
        g = g[g["odds"].notna()]
        if bet == "3連単":
            tan[rid] = {"odds": {c: float(o) for c, o in zip(g["combo"], g["odds"])}}
        elif bet == "単勝":
            win[rid] = {int(c): float(o) for c, o in zip(g["combo"], g["odds"])}
        elif bet == "3連複":   # 12/14 的中重視の買い目の合成オッズ用
            extra["trio"][rid] = {"-".join(map(str, sorted(int(x) for x in c.split("-")))): round(float(o), 1) for c, o in zip(g["combo"], g["odds"])}
        elif bet in ("馬連", "ワイド"):
            extra["uren" if bet == "馬連" else "wide"][rid] = {
                "-".join(map(str, sorted(int(x) for x in c.split("-")))): round(float(o), 1) for c, o in zip(g["combo"], g["odds"])}
    return tan, win, extra


def _n(v):
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def results(df, out, day, now):
    """終わったレース(発走から15分以上)の結果と払戻。取れたものは results_<日付>.json に残して取り直さない"""
    path = os.path.join(out, f"results_{day}.json")
    try:
        got = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        got = {}
    todo = []
    for rid, g in df.groupby("race_id"):
        # 12/14: 結果が出た直後はコーナー通過順がまだ載っていないことがある(当日の馬場の偏りが一日中出なかった)。
        #   通過順が取れていないレースは、取れるまで取り直す
        if rid in got and any(x[3] is not None for x in got[rid].get("rows") or []):
            continue
        try:
            h, m = map(int, str(g["post_time"].iloc[0]).split(":")[:2])
        except ValueError:
            continue
        if day < now.date().isoformat() or now >= now.replace(hour=h, minute=m, second=0, microsecond=0) + datetime.timedelta(minutes=15):
            todo.append(rid)
    if todo:
        try:
            from nar_backfill import fetch_race, NoResult  # noqa: F401
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] 結果の取得を読み込めない: {e}")
            todo = []
    for rid in todo:
        try:
            rows, pays = fetch_race(rid)
        except Exception as e:  # noqa: BLE001
            print(f"  結果まだ {rid}: {str(e)[:60]}")
            continue
        order = [r["umaban"] for r in sorted((r for r in rows if r.get("finish") in (1, 2, 3)), key=lambda r: r["finish"])]
        mx = lambda bt: max([x["payout"] for x in pays if x["bet_type"] == bt] or [None], key=lambda v: v or 0)  # noqa: E731
        if len(order) >= 3:
            if rid in got:
                print(f"  通過順を取り直し {rid}: {sum(1 for r in rows if r.get('c4') not in (None, ''))}頭")
            got[rid] = {"order": order[:3], "pay": mx("3連単"), "p3f": mx("3連複"), "pu": mx("馬連"),
                        # 12/14: 当日の馬場の偏り(第2版AI)用に、各馬の着順と1角・4角の位置
                        "rows": [[r.get("umaban"), r.get("finish"), _n(r.get("c1")), _n(r.get("c4"))] for r in rows]}
            print(f"  結果 {rid}: {order[:3]}")
    os.makedirs(out, exist_ok=True)
    json.dump(got, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    return got


def add_t3(df, data):
    """12/13: 馬券内率(t3)と期待値(ev)を各馬に付ける。
    t3 = ロジスティック(市場の3着内率のlogit, AIの3着内率のlogit, log期待値, log頭数)。係数は t3_model.json
    (南関東 2024〜25年のウォークフォワード予想で学習、2026年で確かめた: 予想80〜90%→実際83%、90%以上→92%)"""
    import numpy as np
    M = json.load(open(os.path.join(HERE, "t3_model.json"), encoding="utf-8"))
    c, b, g2, g3 = M["coef"], M["b"], M["g2"], M["g3"]
    PC = json.load(open(os.path.join(HERE, "pos_cal.json"), encoding="utf-8"))
    lg = lambda x: np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4)))  # noqa: E731
    out = {}
    for rid, g in df.groupby("race_id"):
        g = g[g["odds_win"] > 0]
        if len(g) < 3 or g["pred_win_norm"].isna().all():
            continue
        u = g["umaban"].astype(int).values
        mk = (1 / g["odds_win"].values); mk = mk / mk.sum()
        p2, p3 = mk ** g2, mk ** g3
        n = len(mk); t3m = np.zeros(n); M2 = np.zeros(n); M3 = np.zeros(n)
        for i in range(n):
            for j in range(n):
                if j == i:
                    continue
                d2 = p2.sum() - p2[i]
                for k in range(n):
                    if k in (i, j):
                        continue
                    q = mk[i] * p2[j] / d2 * p3[k] / (p3.sum() - p3[i] - p3[j])
                    t3m[i] += q; t3m[j] += q; t3m[k] += q; M2[j] += q; M3[k] += q
        # 着順別(3連単用): 1着は表の1着率と同じもの(mm_win=オッズとAIの合成。無ければオッズ)。
        # 2・3着はそこからハーヴィル式(γ)で出し、人気ごとのズレで直す(pos_cal.json。1番人気は2着0.89倍・3着0.85倍など)
        pk = np.clip(pd.Series(g["odds_win"].values).rank(method="first").values.astype(int), 1, 8)
        base = g["mm_win"].values if ("mm_win" in g.columns and g["mm_win"].notna().all()) else mk
        base = base / base.sum(); b2, b3 = base ** g2, base ** g3
        B2 = np.zeros(n); B3 = np.zeros(n)
        for i in range(n):
            d2 = b2.sum() - b2[i]
            for j in range(n):
                if j == i:
                    continue
                q = base[i] * b2[j] / d2; B2[j] += q
                d3 = b3.sum() - b3[i] - b3[j]
                for k in range(n):
                    if k not in (i, j):
                        B3[k] += q * b3[k] / d3
        pos = {"1": (base, np.ones(n))}
        for kk, Mk in (("2", B2), ("3", B3)):
            f = np.array([PC[kk][str(x)] for x in pk]); cm = Mk * f; pos[kk] = (cm / cm.sum(), f)
        aw = g["pred_win_norm"].fillna(0).values; aw = aw / aw.sum() if aw.sum() > 0 else aw
        a3 = g["pred_top3_norm"].fillna(0).values; a3 = a3 * 3 / a3.sum() if a3.sum() > 0 else a3
        ev = aw * g["odds_win"].values
        z = c[0] * lg(t3m) + c[1] * lg(a3) + c[2] * np.log(np.clip(ev, 0.01, 50)) + c[3] * np.log(n) + b
        t3 = 1 / (1 + np.exp(-z))
        out[rid] = {int(x): (round(float(t), 3), round(float(e), 2),
                             [round(float(pos[k][0][i]), 3) for k in "123"], [round(float(pos[k][1][i]), 2) for k in "123"],
                             round(float(t3m[i]), 3))
                    for i, (x, t, e) in enumerate(zip(u, t3, ev))}
    for r in data["races"]:
        m = out.get(str(r.get("k", "")))
        if not m:
            continue
        for e in r["ent"]:
            if int(e["c"]) in m:
                e["t3"], e["ev"], e["ps"], e["pf"], e["t3m"] = m[int(e["c"])]


HA = [  # 波乱度: 1番人気の3着内率(第2版)ごとの、2026年の実際(1番人気が3着外・6番人気以下が3着内に来たレースの割合)
    (0.9, 1, "とても堅い", 6, 36), (0.8, 2, "堅い", 16, 45), (0.7, 3, "普通", 23, 49), (0.6, 4, "荒れやすい", 38, 62), (0.0, 5, "大荒れ注意", 50, 70)]


def add_nk2(df, data, day, res):
    """12/14: 第2版AI(乗り替わり・休み明け・脚質・当日の馬場の偏りなどを足したもの)で 2着・3着・3着内 を出し直し、
    展開・当日の偏り・危険な人気馬・波乱度を付ける。失敗しても今までの数字のまま出す"""
    import numpy as np
    rc = os.path.join(ROOT, "data", "nar_results.csv")
    if not os.path.exists(rc):
        print("[nk2] 過去の結果(data/nar_results.csv)が無いので第2版は使わない")
        return
    try:
        import nk2_live
        rows = []
        for rid, v in (res or {}).items():
            no = int(str(rid)[-2:])
            for u, f, c1, c4 in v.get("rows") or []:
                rows.append(dict(race_id=rid, race_no=no, umaban=u, finish=f, c1=c1, c4=c4))
        f = nk2_live.predict(df, day, rc, rows)
    except Exception as e:  # noqa: BLE001
        print(f"[nk2] 失敗したので今までの数字のまま: {e}")
        return
    if f.empty:
        return
    F = {(str(a), int(b)): x for (a, b), x in zip(zip(f["race_id"], f["umaban"]), f.to_dict("records"))}
    for r in data["races"]:
        ent = [e for e in r["ent"] if (r["k"], int(e["c"])) in F]
        if not ent:
            continue
        for e in ent:
            x = F[(r["k"], int(e["c"]))]
            old2, old3 = (e.get("ps") or [0, 0, 0])[1:], None
            e["ps"] = [e.get("ps", [0])[0], round(float(x["p_y2"]), 3), round(float(x["p_y3"]), 3)]
            e["t3"] = round(float(x["p_yt"]), 3)
            # ↑↓ は「オッズとAIの1着率から普通に計算した2着・3着」との比
            e["pf"] = [1.0] + [round(float(n / o), 2) if o else 1.0 for n, o in zip(e["ps"][1:], old2)]
            hf, h4 = x["h_front"], x["h_c4r"]
            e["st"] = "" if h4 != h4 else ("逃" if hf == hf and hf >= 0.4 else "先" if h4 < 0.3 else "中" if h4 < 0.6 else "差")
            nb = []
            if x["first_seen"]:
                nb.append("初出走")
            elif x["tennyu"]:
                nb.append("転入初戦")
            if x["days"] == x["days"] and x["days"] >= 60 and x["runs_since_lay"] == 0:
                nb.append(f"休み明け({int(x['days'] // 7)}週)")
            elif x["runs_since_lay"] == 1:
                nb.append("叩き2戦目")
            if x["jk_change"]:
                ju = x["jk_up"]
                nb.append("乗り替わり" + ("(勝率↑)" if ju == ju and ju >= 0.03 else "(勝率↓)" if ju == ju and ju <= -0.03 else ""))
            dc = x["dist_chg"]
            if dc == dc and abs(dc) >= 200:
                nb.append(("距離延長" if dc > 0 else "距離短縮") + f"{int(abs(dc))}m")
            wg = x["wt_vs_good"]
            if wg == wg and abs(wg) >= 10:
                nb.append(f"好走時より{'+' if wg > 0 else ''}{int(wg)}kg")
            e["nb"] = nb
        x0 = F[(r["k"], int(ent[0]["c"]))]
        nige = [int(e["c"]) for e in ent if e.get("st") == "逃"]
        r["nk2"] = {"nf": int(x0["n_front_r"]), "nige": nige,
                    "bf": None if x0["cum_b_front"] != x0["cum_b_front"] else round(float(x0["cum_b_front"]), 3),
                    "bi": None if x0["cum_b_inner"] != x0["cum_b_inner"] else round(float(x0["cum_b_inner"]), 3),
                    "bn": int(x0["n_prev"] or 0)}
        # 危険な人気馬・信頼できる人気馬(1〜3番人気。第2版の3着内率 ÷ オッズから計算した3着内率)
        od = sorted([e for e in ent if e.get("od")], key=lambda e: e["od"])
        for e in ent:
            x = F[(r["k"], int(e["c"]))]
            e["t3m"] = round(float(x["mk_yt"]), 3)    # オッズだけから見た3着内率(ロジスティック。2024〜26年で合わせたもの)
            e["t3r"] = round(float(x["raw_yt"]), 3)   # 第2版の3着内率(レース内でそろえる前)
        for i, e in enumerate(od[:3]):
            e["dg"] = [i + 1, round(e["t3r"] / e["t3m"], 2)]
        if od:
            ft = od[0]["t3r"]
            for th, lv, nm, a, b in HA:
                if ft >= th:
                    r["nk2"]["ha"] = [lv, nm, a, b, round(ft, 3)]
                    break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "minami"))
    ap.add_argument("--no-results", action="store_true")
    a = ap.parse_args()
    now = datetime.datetime.now(JST)
    day = a.date or now.date().isoformat()
    src = os.path.join(ROOT, "scraper", "scraped_data", f"{day}_racecards_raw_predictions.csv")
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(src):
        p = pd.read_csv(src, dtype={"race_id": str}, encoding="utf-8-sig")
        p = p[p["track"].isin(TRACKS)]
    else:
        p = pd.DataFrame()
    if p.empty:
        data = dict(date=day, updated=now.strftime("%H:%M"), races=[], auto={})
        print(f"{day}: 南関東の開催なし")
    else:
        df = to_jra(p)
        tan, win, extra = load_odds(os.path.join(ROOT, "docs", "odds_history", f"latest_{day}.csv"))
        # 締切前に取った単勝で上書き(予想CSVのオッズは朝の値のことがある)
        for rid, w in win.items():
            m = df["race_id"] == rid
            df.loc[m, "odds_win"] = [w.get(int(u), o) for u, o in zip(df.loc[m, "umaban"], df.loc[m, "odds_win"])]
            df.loc[m, "market_rank"] = df.loc[m, "odds_win"].rank(method="min")
        res = {} if a.no_results else results(df, a.out, day, now)
        data = aite_core.build_data(df, tan, day, res, extra)
        for r in data["races"]:   # 3連単オッズを取った一番下(人気が一番低い組)のオッズ。取れていない組はこれ以上
            o = (tan.get(r["k"]) or {}).get("odds") or {}
            r["tmx"] = max(o.values()) if o else 0
            r["tn"] = len(o)
        add_t3(df, data)
        add_nk2(df, data, day, res)
        for r in data["races"]:
            if r["mode"] == "ai" and r["ent"] and any(e.get("od") for e in r["ent"]):
                r["mode"] = "odds"   # 3連単のオッズはまだ無いが、単勝込みの1着率(mm_win)を使っている
        print(f"{day}: 南関東 {len(data['races'])}レース(3連単オッズあり {sum(1 for r in data['races'] if r['mode'] == 'odds')})")
    json.dump(data, open(os.path.join(a.out, "aite_data.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    tpl = open(os.path.join(HERE, "ui_page.html"), encoding="utf-8").read()
    cfg = dict(name="南関東AI", unit="馬", old="../index.html", rate={"3t": 0.75, "3f": 0.75, "2f": 0.775, "wide": 0.775},
               bts=["3t", "3f", "2f", "wide"], colors={})
    open(os.path.join(a.out, "index.html"), "w", encoding="utf-8").write(tpl.replace("/*CFG*/null", json.dumps(cfg, ensure_ascii=False)))


if __name__ == "__main__":
    main()
