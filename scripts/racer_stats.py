"""選手ページ用の集計(前日までのデータ) → snap/racers.json, snap/motors.json
選手ごと: コース別(直近6か月・1年)の出走数・1着率・2連対率・3連対率・平均ST・ST順位、決まり手(1コースの逃げ・差され・まくられ・まくられ差し、
2〜6コースの差し・まくり・まくり差し)、直近10走(日付・場・進入・ST/ST順・着順・組番)
モーター: 場×番号ごとの直近120日の出走数・2連対率・3連対率"""
import os, json, numpy as np, pandas as pd
NAME = {1:"桐生",2:"戸田",3:"江戸川",4:"平和島",5:"多摩川",6:"浜名湖",7:"蒲郡",8:"常滑",9:"津",10:"三国",11:"びわこ",12:"住之江",
        13:"尼崎",14:"鳴門",15:"丸亀",16:"児島",17:"宮島",18:"徳山",19:"下関",20:"若松",21:"芦屋",22:"福岡",23:"唐津",24:"大村"}
K = ["date", "jcd", "rno"]

def main():
    r = pd.read_csv("data/result.csv", low_memory=False)
    p = pd.read_csv("data/program.csv", usecols=K + ["boat", "toban", "motor"], low_memory=False)
    r = r.merge(p, on=K + ["boat", "toban"], how="left")
    # レースのランク(一般・女子戦・G3以上)
    import sys; sys.path.insert(0, os.path.dirname(__file__))
    from predict_day import guess_grade
    pt = pd.read_csv("data/program.csv", usecols=K + ["title"], low_memory=False).drop_duplicates(K)
    r = r.merge(pt, on=K, how="left"); t = r["title"].fillna("")
    gm = {x: guess_grade(x) for x in t.unique()}
    r["gcat"] = np.where(t.map(gm) != "一般", "G", "ip")
    r["lady"] = t.str.contains("レディース|ヴィーナス|ビーナス|女子")
    r["d"] = pd.to_datetime(r["date"].astype(str))
    asof = r["d"].max(); r = r[r["d"] > asof - pd.Timedelta(days=366)].copy()
    r["stv"] = r["st"].where(r["st_f"] == 0)
    r["st_rk"] = r.groupby(K)["stv"].rank(method="min")
    w = r[r["finish"] == 1][K + ["boat", "course", "kimarite"]].rename(columns={"boat": "wb", "course": "wc", "kimarite": "wk"})
    r = r.merge(w, on=K, how="left")
    # 12/8: 選手ごとの過去(1年)の着順と「そのレースの1着のコース・決まり手」→ 先頭艇別連対率(選手の過去)用。predict_day.py が今日の選手の分だけ集計する
    KC = {"逃げ": 1, "差し": 2, "まくり": 3, "まくり差し": 4, "抜き": 5, "恵まれ": 5}
    hh = r[r["course"].notna() & r["wc"].notna()]
    pd.DataFrame(dict(toban=hh["toban"].astype("int32"), di=hh["date"].astype("int32"), jcd=hh["jcd"].astype("int8"), course=hh["course"].astype("int8"),
                      fin=pd.to_numeric(hh["finish"], errors="coerce").fillna(9).astype("int8"), wc=hh["wc"].astype("int8"),
                      wk=hh["wk"].map(KC).fillna(0).astype("int8"), cat=np.where(hh["lady"], 1, np.where(hh["gcat"] == "G", 2, 0)).astype("int8"))
                 ).to_parquet("snap/racer_hist.parquet", index=False)
    top3 = r[r["finish"] <= 3].sort_values("finish").groupby(K)["boat"].apply(lambda x: "".join(map(str, x))).rename("combo")
    r = r.merge(top3, on=K, how="left")
    out = {}
    for per, days in (("m6", 182), ("y1", 366)):
        x = r[r["d"] > asof - pd.Timedelta(days=days)]
        g = x.groupby(["toban", "course"]).agg(n=("finish", "size"), w=("finish", lambda s: (s == 1).sum()), t2=("finish", lambda s: (s <= 2).sum()),
                                               t3=("finish", lambda s: (s <= 3).sum()), st=("stv", "mean"), sr=("st_rk", "mean"))
        for (tb, c), v in g.iterrows():
            if pd.isna(c): continue
            o = out.setdefault(int(tb), {}).setdefault(per, {"c": {}, "k": {}})
            o["c"][int(c)] = [int(v.n), round(v.w / v.n, 3), round(v.t2 / v.n, 3), round(v.t3 / v.n, 3), None if pd.isna(v.st) else round(v.st, 3), None if pd.isna(v.sr) else round(v.sr, 2)]
        # ランク別のコース別スタート(出走・平均ST・ST順位)
        for cat, sel in (("ip", (x["gcat"] == "ip") & ~x["lady"]), ("lady", x["lady"]), ("G", x["gcat"] == "G")):
            gg = x[sel].groupby(["toban", "course"]).agg(n=("finish", "size"), st=("stv", "mean"), sr=("st_rk", "mean"))
            for (tb, c), v in gg.iterrows():
                if pd.isna(c): continue
                o = out.setdefault(int(tb), {}).setdefault(per, {"c": {}, "k": {}})
                o.setdefault("g", {}).setdefault(cat, {})[int(c)] = [int(v.n), None if pd.isna(v.st) else round(v.st, 3), None if pd.isna(v.sr) else round(v.sr, 2)]
        # コースごとの決まり手率(そのコースで走った回数に対する割合)
        for (tb, c), g3 in x.dropna(subset=["course"]).groupby(["toban", "course"]):
            n = len(g3); c = int(c); o = out.setdefault(int(tb), {}).setdefault(per, {"c": {}, "k": {}})
            if c == 1:
                kk = {"逃げ": ((g3.finish == 1) & (g3.wk == "逃げ")).sum(), "差され": ((g3.finish != 1) & (g3.wk == "差し")).sum(),
                      "まくられ": ((g3.finish != 1) & (g3.wk == "まくり")).sum(), "まくられ差し": ((g3.finish != 1) & (g3.wk == "まくり差し")).sum()}
            else:
                kk = {km: ((g3.finish == 1) & (g3.wk == km)).sum() for km in ("差し", "まくり", "まくり差し", "抜き")}
                kk["逃し"] = ((g3.finish == 2) & (g3.wk == "逃げ")).sum() if c == 2 else 0   # 2コース: 1コースに逃げられて2着
            o.setdefault("kc", {})[c] = dict({k: round(v / n, 3) for k, v in kk.items()}, n=n)
        c1 = x[x["course"] == 1]
        k1 = c1.groupby("toban").agg(n=("finish", "size"), nige=("wk", lambda s: 0), )
        for tb, g1 in c1.groupby("toban"):
            n = len(g1); o = out.setdefault(int(tb), {}).setdefault(per, {"c": {}, "k": {}})
            o["k"]["逃げ"] = round(((g1.finish == 1) & (g1.wk == "逃げ")).sum() / n, 3)
            for lab, km in (("差され", "差し"), ("まくられ", "まくり"), ("まくられ差し", "まくり差し")):
                o["k"][lab] = round(((g1.finish != 1) & (g1.wk == km)).sum() / n, 3)
            o["k"]["n1"] = n
        c26 = x[x["course"] >= 2]
        for tb, g2 in c26.groupby("toban"):
            n = len(g2); o = out.setdefault(int(tb), {}).setdefault(per, {"c": {}, "k": {}})
            for km in ("差し", "まくり", "まくり差し"):
                o["k"][km] = round(((g2.finish == 1) & (g2.wk == km)).sum() / n, 3)
            o["k"]["n26"] = n
    # 枠番別の直近10走(全国): 枠番ごとに、その枠で走った最後の10走
    def row(a):
        return [str(int(a.date)), NAME.get(int(a.jcd), ""), int(a.rno), None if pd.isna(a.course) else int(a.course),
                None if pd.isna(a.st) else (("F" if a.st_f else "") + f"{a.st:.2f}"[1:]), None if pd.isna(a.st_rk) else int(a.st_rk),
                a.fin_raw if pd.isna(a.finish) else int(a.finish), a.combo if isinstance(a.combo, str) else ""]
    wl = r.sort_values(["d", "rno"]).groupby(["toban", "boat"]).tail(10)
    for (tb, bt), g in wl.groupby(["toban", "boat"]):
        out.setdefault(int(tb), {}).setdefault("wk", {})[int(bt)] = [row(a) for a in g.itertuples()]
    last = r.sort_values(["d", "rno"]).groupby("toban").tail(10)
    for tb, g in last.groupby("toban"):
        out.setdefault(int(tb), {})["last"] = [[str(int(a.date)), NAME.get(int(a.jcd), ""), int(a.rno), None if pd.isna(a.course) else int(a.course),
                                                 None if pd.isna(a.st) else (("F" if a.st_f else "") + f"{a.st:.2f}"[1:]), None if pd.isna(a.st_rk) else int(a.st_rk),
                                                 a.fin_raw if pd.isna(a.finish) else int(a.finish), a.combo if isinstance(a.combo, str) else ""] for a in g.itertuples()]
    os.makedirs("snap", exist_ok=True)
    lead_stats(r); lead_stats(r, "course", "snap/lead_c.json")
    json.dump(out, open("snap/racers.json", "w"), ensure_ascii=False, separators=(",", ":"))
    m = r[r["d"] > asof - pd.Timedelta(days=120)].dropna(subset=["motor"])
    mg = m.groupby(["jcd", "motor"]).agg(n=("finish", "size"), t2=("finish", lambda s: (s <= 2).mean()), t3=("finish", lambda s: (s <= 3).mean()), w=("finish", lambda s: (s == 1).mean()))
    json.dump({f"{int(j)}_{int(mo)}": [int(v.n), round(v.w, 3), round(v.t2, 3), round(v.t3, 3)] for (j, mo), v in mg.iterrows()}, open("snap/motors.json", "w"), separators=(",", ":"))
    print("racers", len(out), "asof", asof.date(), os.path.getsize("snap/racers.json") // 1024, "KB")

def lead_stats(r, col="boat", path="snap/lead.json"):
    """先頭艇別連対率(過去1年・6か月・3か月): 場×レースのランク(全て・一般戦・女子戦・SG/G1〜G3)×1着の枠 → [レース数, 2着率(枠1〜6), 3着率(枠1〜6)]。
    場ごとのほかに全国("0")も。 → snap/lead.json
    12/10: col="course" で「1着のコース × 2着・3着のコース」の版も(snap/lead_c.json。進入を入れ直したとき用)"""
    x = r.drop_duplicates(K + ["boat"])
    if col != "boat": x = x[x[col].notna()]
    pos = x[x["finish"].isin([1, 2, 3])].pivot_table(index=K, columns="finish", values=col, aggfunc="first").dropna()
    pos.columns = ["f1", "f2", "f3"]; pos = pos.reset_index()
    rc = x.drop_duplicates(K)[K + ["gcat", "lady"]]; pos = pos.merge(rc, on=K, how="left")
    # 12/7: 期間も選べるように(直近1年・6か月・3か月) → L[場][期間][ランク][1着の枠]
    dd = x.drop_duplicates(K)[K + ["d"]]; pos = pos.merge(dd, on=K, how="left"); asof = pos["d"].max()
    L = {}
    for per, days in (("y1", 366), ("m6", 182), ("m3", 91)):
        pp = pos[pos["d"] > asof - pd.Timedelta(days=days)]
        for scope, g0 in [("0", pp)] + [(str(int(j)), g) for j, g in pp.groupby("jcd")]:
            for cat, sel in (("all", g0["f1"] > 0), ("ip", (g0["gcat"] == "ip") & ~g0["lady"].astype(bool)), ("lady", g0["lady"].astype(bool)), ("G", g0["gcat"] == "G")):
                g1 = g0[sel]
                for h, g in g1.groupby("f1"):
                    n = len(g)
                    L.setdefault(scope, {}).setdefault(per, {}).setdefault(cat, {})[str(int(h))] = [n, [round((g["f2"] == b).mean(), 3) for b in range(1, 7)], [round((g["f3"] == b).mean(), 3) for b in range(1, 7)]]
    json.dump(L, open(path, "w"), separators=(",", ":"))
    print(path, os.path.getsize(path) // 1024, "KB")

if __name__ == "__main__":
    main()
