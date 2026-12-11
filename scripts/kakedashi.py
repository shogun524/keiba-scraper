"""ボート: 勝負駆け(12/11)。予選の途中の得点率から、各レースの前の時点で「予選突破のボーダーとの差」を作る。
得点: 1着10・2着8・3着6・4着4・5着2・6着1、F・L・欠場・失格などは0(準優のある節の予選だけ)。
レースの前の時点 = その日より前の日までの予選の得点(同じ日の前のレースは含めない)。
ボーダー = その時点で得点率が突破人数(準優の艇数)番目の選手の得点率。
作るもの(1行=1レース1艇): kd_day(予選の何日目か)、kd_last(予選最終日か)、kd_rate(今の得点率)、kd_rank(節の中の順位)、
  kd_gap(ボーダーとの差)、kd_need(突破に必要な点のめやす)、kd_k(突破人数)
"""
import numpy as np, pandas as pd
import yosen

PTS = {1: 10, 2: 8, 3: 6, 4: 4, 5: 2, 6: 1}


def build(p, r):
    p = yosen.meets(p)
    rc = p["race_class"].astype(str)
    p["semi"] = rc.str.contains("準優"); p["final"] = rc.str.contains("優勝戦") & ~p["semi"]
    M = p.groupby("meet").agg(semi_d=("d", lambda s: s[p.loc[s.index, "semi"]].min()), n_semi=("semi", "sum"))
    M = M[M.semi_d.notna()]
    p = p.merge(M, left_on="meet", right_index=True)
    q = p[p["d"] < p["semi_d"]].copy()                     # 予選の日
    q = q.merge(r[["date", "jcd", "rno", "boat", "finish"]], on=["date", "jcd", "rno", "boat"], how="left")
    q["pt"] = q["finish"].map(PTS).fillna(0); q["ran"] = 1
    qd = sorted(q["d"].unique())
    # 日ごとの累積(その日より前)
    day = q.groupby(["meet", "toban", "d"]).agg(pt=("pt", "sum"), ran=("ran", "sum")).reset_index().sort_values(["meet", "toban", "d"])
    day["cpt"] = day.groupby(["meet", "toban"])["pt"].cumsum() - day["pt"]; day["cran"] = day.groupby(["meet", "toban"])["ran"].cumsum() - day["ran"]
    day["kd_rate"] = np.where(day["cran"] > 0, day["cpt"] / day["cran"].clip(lower=1), np.nan)
    last = q.groupby("meet")["d"].max().rename("last_d"); first = q.groupby("meet")["d"].min().rename("first_d")
    day = day.merge(last, left_on="meet", right_index=True).merge(first, left_on="meet", right_index=True).merge(M[["n_semi"]], left_on="meet", right_index=True)
    day["kd_day"] = (day["d"] - day["first_d"]).dt.days + 1; day["kd_last"] = (day["d"] == day["last_d"]).astype(int)
    day["kd_k"] = day["n_semi"]
    day["kd_rank"] = day.groupby(["meet", "d"])["kd_rate"].rank(ascending=False, method="min")
    def border(g):
        k = 18 if len(g) >= 36 else max(1, len(g) // 2)   # 本番は準優の艇数が前もって分からないので18(少ない節は半分)
        s = g["kd_rate"].dropna().sort_values(ascending=False)
        return s.iloc[k - 1] if len(s) >= k else np.nan
    b = day.groupby(["meet", "d"]).apply(border).rename("kd_border").reset_index()
    day = day.merge(b, on=["meet", "d"])
    day["kd_gap"] = day["kd_rate"] - day["kd_border"]
    # その日の予選の出走数(あと何走)
    left = q.groupby(["meet", "toban", "d"])["ran"].sum().rename("kd_today").reset_index()
    tot = q.groupby(["meet", "toban"])["ran"].sum().rename("kd_total").reset_index()
    day = day.merge(left, on=["meet", "toban", "d"]).merge(tot, on=["meet", "toban"])
    # ボーダーに届くのに必要な1走あたりの点(残り全部で)
    rem = (day["kd_total"] - day["cran"]).clip(lower=1)
    day["kd_need"] = (day["kd_border"] * day["kd_total"] - day["cpt"]) / rem
    day["kd_cran"] = day["cran"]
    out = q[["date", "jcd", "rno", "boat", "toban", "meet", "d"]].merge(day[["meet", "toban", "d", "kd_rate", "kd_rank", "kd_gap", "kd_need", "kd_day", "kd_last", "kd_k", "kd_today", "kd_cran"]], on=["meet", "toban", "d"])
    return out


def live(day, prog_today, program, kfile):
    """本番用: 今日のレースの前の時点の得点率など。program(d) は番組表、kfile(d) は成績(K)のファイルのパス(無ければ None)
    → DataFrame(jcd, toban, kd_rate, kd_rank, kd_gap, kd_day, kd_cran)。準優・優勝戦がある日の場は入れない"""
    import datetime as dt, re as _re
    from parse_mbrace import parse_k, read
    out = []
    for jcd, g in prog_today.groupby("jcd"):
        t = str(g["title"].iloc[0]); mm = _re.search(r"(\d+)日目", t); n = int(mm.group(1)) if mm else (1 if "初日" in t else None)
        rc = g["race_class"].astype(str)
        if not n or rc.str.contains("準優|優勝").any(): continue
        rows = []; res = []
        for i in range(1, n):
            d = day - dt.timedelta(days=n - i)
            P = program(d); P = P[P["jcd"].astype(int) == int(jcd)]
            if not len(P): rows = None; break
            rows.append(P)
            kp = kfile(d)
            if kp is None: rows = None; break
            R, _ = parse_k(read(kp), f"{d:%Y%m%d}"); R = pd.DataFrame(R); res.append(R[R["jcd"].astype(int) == int(jcd)])
        if rows is None: continue
        T = g[["toban"]].drop_duplicates()
        if rows:
            P = pd.concat(rows); R = pd.concat(res)
            for c in ["rno", "boat"]: P[c] = P[c].astype(int); R[c] = R[c].astype(int)
            P["date"] = P["date"].astype(str); R["date"] = R["date"].astype(str)
            q = P.merge(R[["date", "rno", "boat", "finish"]], on=["date", "rno", "boat"], how="left")
            q["pt"] = pd.to_numeric(q["finish"], errors="coerce").map(PTS).fillna(0)
            a = q.groupby("toban").agg(cpt=("pt", "sum"), cran=("pt", "size")).reset_index()
            T = T.merge(a, on="toban", how="left")
        else:
            T["cpt"] = np.nan; T["cran"] = np.nan
        T["kd_rate"] = T["cpt"] / T["cran"]
        T["kd_rank"] = T["kd_rate"].rank(ascending=False, method="min")
        k = 18 if len(T) >= 36 else max(1, len(T) // 2)
        sr = T["kd_rate"].dropna().sort_values(ascending=False)
        T["kd_gap"] = T["kd_rate"] - (sr.iloc[k - 1] if len(sr) >= k else np.nan)
        T["kd_day"] = n; T["kd_cran"] = T["cran"]; T["jcd"] = int(jcd)
        out.append(T[["jcd", "toban", "kd_rate", "kd_rank", "kd_gap", "kd_day", "kd_cran"]])
    return pd.concat(out) if out else pd.DataFrame(columns=["jcd", "toban", "kd_rate", "kd_rank", "kd_gap", "kd_day", "kd_cran"])
