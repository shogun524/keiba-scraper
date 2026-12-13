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
        elif bet in ("馬連", "ワイド"):
            extra["uren" if bet == "馬連" else "wide"][rid] = {
                "-".join(map(str, sorted(int(x) for x in c.split("-")))): round(float(o), 1) for c, o in zip(g["combo"], g["odds"])}
    return tan, win, extra


def results(df, out, day, now):
    """終わったレース(発走から15分以上)の結果と払戻。取れたものは results_<日付>.json に残して取り直さない"""
    path = os.path.join(out, f"results_{day}.json")
    try:
        got = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        got = {}
    todo = []
    for rid, g in df.groupby("race_id"):
        if rid in got:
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
            got[rid] = {"order": order[:3], "pay": mx("3連単"), "p3f": mx("3連複"), "pu": mx("馬連")}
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
                             [round(float(pos[k][0][i]), 3) for k in "123"], [round(float(pos[k][1][i]), 2) for k in "123"])
                    for i, (x, t, e) in enumerate(zip(u, t3, ev))}
    for r in data["races"]:
        m = out.get(str(r.get("k", "")))
        if not m:
            continue
        for e in r["ent"]:
            if int(e["c"]) in m:
                e["t3"], e["ev"], e["ps"], e["pf"] = m[int(e["c"])]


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
