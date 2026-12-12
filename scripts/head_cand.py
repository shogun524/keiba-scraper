"""ボート: 頭候補(12/12)。AIの1着率が一番高い艇をそのまま出すのではなく、過去の統計で補正してから頭を選ぶ。
1) 補正: 「同じコース × 同じAIの1着率の帯」の艇が過去に実際に何%1着になったか(少ない帯は全体に寄せる)で、AIの1着率を直す
   さらに、その帯の艇を頭にして3連単を買ったときの過去の回収率も数える
2) 頭の選び方をいくつか試し、サイトのおすすめ(頭ごとに確率の高い順に、その頭の70%を覆うか6点まで)で買ったときの回収率・的中率で比べる
   2026年1〜6月で決めて、7〜12月で確かめる(どちらもAIの学習に使っていない)
使い方: python scripts/head_cand.py   → 結果を表示し、snap/head_stats.json(本番の補正表)を保存
"""
import json, itertools, numpy as np, pandas as pd

K = ["date", "jcd", "rno"]
PB = [0, .03, .06, .10, .15, .20, .30, .40, .50, .60, .70, 1.01]
COV, MAXH = .7, 6


def harville(p):
    """1着率 → 3連単の各目の確率"""
    J = {}
    for a, b, c in itertools.permutations(p, 3):
        pa, pb = p[a], p[b]
        if pa >= .999 or pa + pb >= .999: continue
        J[(a, b, c)] = pa * pb / (1 - pa) * p[c] / (1 - pa - pb)
    s = sum(J.values()); return {k: v / s for k, v in J.items()} if s else J


def recs(J, heads):
    out = []
    for h in heads:
        L = sorted([(k, v) for k, v in J.items() if k[0] == h], key=lambda t: -t[1]); tot = sum(v for _, v in L); cv = n = 0
        for k, v in L:
            if n >= MAXH or cv >= COV * tot: break
            out.append(k); cv += v; n += 1
    return out


def load():
    t = pd.read_parquet("data/st_eval.parquet")
    pc = [c for c in t.columns if c.startswith("p_")][-1]
    t = t.rename(columns={pc: "p"})
    for c in ["date", "jcd", "rno", "boat"]: t[c] = t[c].astype(int)
    t["course"] = t["ex_course"].where(t["ex_course"].notna(), t["boat"]).astype(int)
    st = pd.read_csv("data/payout.csv"); st = st[(st.bet == "st") & (st.date >= 20260101)].drop_duplicates(K)
    st["win"] = st.combo.str.split("-").apply(lambda x: tuple(int(v) for v in x) if len(x) == 3 and all(v.isdigit() for v in x) else None)
    st = st[st.win.notna()][K + ["win", "yen"]].rename(columns={"win": "wc"})
    for c in K: st[c] = st[c].astype(int)
    t = t.merge(st, on=K)
    t["pb"] = pd.cut(t.p, PB, right=False).astype(str)
    t["rk"] = t.groupby(K)["p"].rank(ascending=False, method="first").astype(int)
    return t


def stats(t):
    """補正表: (コース, AIの帯) → 実際の1着率(少ない帯は全体の比に寄せる)と、頭で全部流したときの回収率"""
    t = t.copy(); t["is_head"] = t.apply(lambda r: r.wc[0] == r.boat, axis=1); t["ret"] = np.where(t.is_head, t.yen, 0)
    g = t.groupby(["course", "pb"]).agg(n=("p", "size"), w=("win", "sum"), p=("p", "mean"), ret=("ret", "sum")).reset_index()
    a = t.groupby("pb").agg(w=("win", "sum"), p=("p", "sum")); ratio = (a.w / a.p).to_dict()
    k = 200
    g["adj"] = (g.w + k * g.p * g.pb.map(ratio)) / (g.n + k)          # 実際の1着率(寄せたもの)
    g["fac"] = g.adj / g.p                                             # AIの1着率に掛ける倍率
    g["roi"] = g.ret / (g.n * 20 * 100)                                # 頭で20点流したときの回収率
    return g


def apply_stats(t, g):
    m = t.merge(g[["course", "pb", "fac", "roi", "adj", "n"]].rename(columns={"n": "sn"}), on=["course", "pb"], how="left")
    m["fac"] = m["fac"].fillna(1.0); m["pa"] = m.p * m.fac
    m["pa"] = m.pa / m.groupby(K)["pa"].transform("sum")
    return m


def races(m):
    """レースごとにまとめておく(何度も数えるので)"""
    out = []
    for _, g in m.groupby(K):
        p = dict(zip(g.boat, g.p)); out.append(dict(p=p, pa=dict(zip(g.boat, g.pa)), roi=dict(zip(g.boat, g.roi.fillna(0))), J=harville(p), wc=g.wc.iloc[0], yen=g.yen.iloc[0]))
    return out


def evaluate(L, rule):
    pts = ret = hit = n = 0
    for x in L:
        heads = choose(x, rule)
        if not heads: continue
        T = recs(x["J"], heads)
        pts += len(T); n += 1
        if x["wc"] in T: ret += x["yen"]; hit += 1
    return (ret / (pts * 100) if pts else 0, hit / n if n else 0, pts / n if n else 0, n)


def choose(x, rule):
    kind, th = rule[0], rule[1]
    d = x["pa"] if kind == "adj" else x["p"]
    if rule[2] == "th":
        H = [b for b, v in d.items() if v >= th]
    else:   # 合わせて th を覆うまで上から
        H = []; c = 0
        for b, v in sorted(d.items(), key=lambda t: -t[1]):
            if c >= th: break
            H.append(b); c += v
    if len(rule) > 3:   # 過去の回収率が低い帯は頭にしない
        H = [b for b in H if x["roi"].get(b, 0) >= rule[3]] or H[:1]
    return H


def main():
    t = load()
    h1 = t[t.date < 20260701]; h2 = t[t.date >= 20260701]
    g = stats(h1)
    print("補正表(1〜6月、AIの帯ごとの実際の1着率 / AI)の例")
    print(g[g.course.isin([1, 2, 4, 6])].pivot_table(index="pb", columns="course", values="fac").round(2).to_string())
    m1, m2 = races(apply_stats(h1, g)), races(apply_stats(h2, g))
    rules = [("ai", 0.0, "top1")] if False else []
    for kind in ("ai", "adj"):
        for th in (.15, .20, .25, .30, .35, .40): rules.append((kind, th, "th"))
        for th in (.5, .6, .7, .8): rules.append((kind, th, "cov"))
    res = []
    for r in rules:
        a = evaluate(m1, r); res.append((a[0], r, a))
        print(r, "1〜6月", tuple(round(x, 3) for x in a[:3]), flush=True)
    res.sort(key=lambda x: -x[0])
    best = res[:4]
    # 過去の回収率で絞る版
    for _, r, _ in best[:2]:
        for rt in (.6, .7, .8):
            rr = r + (rt,); a = evaluate(m1, rr); res.append((a[0], rr, a)); print(rr, "1〜6月", tuple(round(x, 3) for x in a[:3]), flush=True)
    res.sort(key=lambda x: -x[0])
    print("\n1〜6月で回収率が高い順 → 7〜12月で確かめ")
    for roi, r, a in res[:8]:
        b = evaluate(m2, r); print(r, "1〜6月", tuple(round(x, 3) for x in a[:3]), "| 7〜12月", tuple(round(x, 3) for x in b[:3]))
    # 本番の補正表(1〜12月全部)
    G = stats(t)
    lab = [str(pd.Interval(PB[i], PB[i + 1], closed="left")) for i in range(len(PB) - 1)]
    G["bi"] = G.pb.map({l: i for i, l in enumerate(lab)})
    # {コース|帯の番号: [AIに掛ける倍率, 実際の1着率, 件数, 頭で20点流した回収率]}
    json.dump({"pb": PB, "t": {f"{int(r.course)}|{int(r.bi)}": [round(float(r.fac), 3), round(float(r.adj), 4), int(r.n), round(float(r.roi), 3)] for r in G.itertuples() if r.bi == r.bi}},
              open("snap/head_stats.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
