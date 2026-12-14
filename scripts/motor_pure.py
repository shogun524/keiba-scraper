"""モーターの素質指数(12/14夜)。選手の情報と、選手との相性・癖を抜いて、モーターそのものだけを数値にする。

考え方: レースの中での差を「コースの分 + 選手の力 + モーターの力 + 体重・チルトなど」の足し算で表す。
  - 足し算だけで表すので、「この選手とこのモーターは合う」という相性(掛け算の部分)は入らない。
  - 選手の力とモーターの力を同時に推定するので、「強い選手が乗っていたから成績がいい」分はモーターに入らない。
  - チルト・体重は選手が決めるもの・選手のものなので、別の項にして抜く。
  - 値はレースの中の平均との差で見る(天気・水面・その日の場の調子は消える)。
2つの指数:
  mp_tj : 展示タイムで見たモーターの速さ(秒。マイナスほど速い)
  mp_t3 : 3着内で見たモーターの強さ(3着内率の上乗せ。プラスほど強い)
リーク対策: 選手の力・コースの分は「その月より前の12か月」で推定し直す(毎月)。
  モーター指数は、そのモーターの今の期(新モーターに替わってから)の「前日まで」の残り(実際 − 選手・コース・体重の分)を、
  件数が少ないうちは0に寄せて平均したもの。
出力: data/motor_pure.parquet(学習・検証用)、snap/motor_pure.json(予測用: 場×モーター番号の最新値)
"""
import sys, os, json, time, numpy as np, pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
sys.path.insert(0, os.path.dirname(__file__))
from motor_index import motor_period

KEY = ["date", "jcd", "rno"]
K_TJ, K_T3 = 8.0, 30.0   # 0に寄せる強さ(走数)
H_TJ, H_T3 = 10.0, 15.0  # 12/15: 直近重視。この走数ごとに古い走りの重みを半分にする(2026年で、期の全部を同じ重みより当たる: 着 0.097→0.11〜0.12、展示 0.30→0.38〜0.40)
WIN = 12                 # 選手の力を見る月数

def prep():
    f = pd.read_parquet("data/feat.parquet", columns=KEY + ["boat", "toban", "motor", "bweight", "weight", "tilt", "tenji", "course", "finish", "top3", "motor_2r"])
    f = f[f.groupby(KEY)["boat"].transform("size") == 6].copy()
    f["jcd"] = f["jcd"].astype(int)
    f = motor_period(f)
    f["ym"] = f["date"] // 100
    f["rid"] = f.groupby(KEY).ngroup()
    f["mk"] = f.groupby(["jcd", "motor", "mp"]).ngroup()
    f["rk"] = f["toban"].astype("category").cat.codes
    c = f["course"].fillna(f["boat"]).clip(1, 6).astype(int)
    f["vc"] = (f["jcd"] - 1) * 6 + (c - 1)          # 場×コース
    f["tj_ok"] = f["tenji"].between(6.3, 7.4) & (f.groupby("rid")["tenji"].transform(lambda s: s.between(6.3, 7.4).sum()) == 6)
    f["t3_ok"] = f["finish"].notna() & (f.groupby("rid")["finish"].transform(lambda s: s.notna().sum()) == 6)
    for col in ("bweight", "weight", "tilt"):
        f[col] = f[col].astype(float).fillna(f[col].astype(float).median())
    return f.sort_values(["rid", "boat"]).reset_index(drop=True)

def design(g, nR, nM, nV, use_motor=True):
    """レースの中の平均を引いた設計行列。g は1レース6行がそろって並んでいる"""
    n = len(g); rows = np.arange(n)
    blocks = []
    def dem(col, size):
        A = sp.csr_matrix((np.ones(n), (rows, g[col].values)), shape=(n, size))
        # 同じレースの6行の平均を引く: A - P A (P はレース内平均)
        R = sp.csr_matrix((np.full(n, 1 / 6), (rows, g["_r"].values)), shape=(n, n // 6))
        return A - R @ (R.T @ A) * 6
    g = g.copy(); g["_r"] = np.repeat(np.arange(n // 6), 6)
    blocks.append(dem("rk", nR))
    blocks.append(dem("vc", nV))
    if use_motor: blocks.append(dem("mk", nM))
    Z = g[["bweight", "weight", "tilt"]].values
    Z = Z - Z.reshape(-1, 6, 3).mean(1).repeat(6, 0)
    blocks.append(sp.csr_matrix(Z))
    return sp.hstack(blocks).tocsr(), g

def ydem(g, col):
    y = g[col].astype(float).values
    return y - y.reshape(-1, 6).mean(1).repeat(6)

def run():
    t0 = time.time()
    f = prep(); nR, nM, nV = f.rk.max() + 1, f.mk.max() + 1, 144
    f["y_tj"] = np.nan; f["y_t3"] = np.nan
    yms = sorted(f.ym.unique()); res = {"tj": np.full(len(f), np.nan), "t3": np.full(len(f), np.nan)}; lastb = {}
    for i, ym in enumerate(yms):
        if i < WIN: continue
        tr_m = yms[i - WIN:i]; idx_te = np.where(f.ym.values == ym)[0]
        te = f.iloc[idx_te]
        for tg, okc, ycol in (("tj", "tj_ok", "tenji"), ("t3", "t3_ok", "top3")):
            tr = f[f.ym.isin(tr_m) & f.groupby("rid")[okc].transform("all")]
            X, _ = design(tr, nR, nM, nV); y = ydem(tr, ycol)
            b = lsqr(X, y, damp=0.5 if tg == "t3" else 0.05, iter_lim=300)[0]; lastb[tg] = b
            # 選手・コース・体重チルトの分だけ(モーターの分は使わない)で、その月のレースの「残り」を出す
            okte = te.groupby("rid")[okc].transform("all").values
            g = te[okte]
            Xt, _ = design(g, nR, nM, nV, use_motor=False)
            bb = np.concatenate([b[:nR + nV], b[nR + nV + nM:]])
            r = ydem(g, ycol) - Xt @ bb
            res[tg][idx_te[okte]] = r
        print(ym, f"{time.time() - t0:.0f}s", flush=True)
    f["r_tj"] = res["tj"]; f["r_t3"] = res["t3"]
    # モーター指数: 同じモーター・同じ期の、前日までの残りを直近ほど重く平均(0に寄せる)。古い走りは H 走ごとに重み半分
    out = f[KEY + ["boat", "motor", "mp", "mk", "r_tj", "r_t3"]].copy()
    for tg, k, hl in (("tj", K_TJ, H_TJ), ("t3", K_T3, H_T3)):
        d = f.dropna(subset=["r_" + tg]).groupby(["mk", "date"])["r_" + tg].agg(["sum", "count"]).reset_index().sort_values(["mk", "date"])
        ev, en = np.empty(len(d)), np.empty(len(d)); i = 0
        for _, g in d.groupby("mk", sort=False):
            S = N = 0.0
            for sm, ct in zip(g["sum"].values, g["count"].values):
                ev[i] = S; en[i] = N; i += 1
                fac = 0.5 ** (ct / hl); S = S * fac + sm; N = N * fac + ct
        d["s"], d["n"] = ev, en
        x = out[["mk", "date"]].merge(d[["mk", "date", "s", "n"]], on=["mk", "date"], how="left")
        out["mp_" + tg] = (x["s"] / (x["n"] + k)).values
        out["mp_" + tg] = out.groupby("mk")["mp_" + tg].transform(lambda s: s.ffill()).fillna(0)
    out["mp_n"] = out.groupby("mk").cumcount()
    out.to_parquet("data/motor_pure.parquet", index=False)
    # 予測用: 各場の最新の期の、全部の走りを使った値
    last = f[f.mp == f.groupby("jcd")["mp"].transform("max")]
    def dec(g, col, hl):
        S = N = 0.0
        for _, z in g.dropna(subset=[col]).groupby("date"):
            fac = 0.5 ** (len(z) / hl); S = S * fac + float(z[col].sum()); N = N * fac + len(z)
        return S, N
    M, A = {}, {}
    for (j, mt), g in last.groupby(["jcd", "motor"]):
        sj, nj = dec(g, "r_tj", H_TJ); s3, n3 = dec(g, "r_t3", H_T3)
        M.setdefault(str(j), {})[str(int(mt))] = [round(sj / (nj + K_TJ), 4), round(s3 / (n3 + K_T3), 4), int(g.r_t3.notna().sum())]
        A.setdefault(str(j), {})[str(int(mt))] = [round(sj, 5), round(nj, 4), round(s3, 5), round(n3, 4), int(g.r_t3.notna().sum())]
    # 毎日の足し込み用(motor_pure_update.py): 最後の月の「選手の力・場×コース・体重チルト」の係数と、今の期のモーターごとの(直近重視の)合計・重み
    tob = f.drop_duplicates("rk").set_index("rk")["toban"]
    C = {tg: dict(racer={str(int(tob[i])): round(float(b[i]), 5) for i in tob.index},
                  vc=[round(float(x), 5) for x in b[nR:nR + nV]], z=[float(x) for x in b[nR + nV + nM:]]) for tg, b in lastb.items()}
    start = {str(j): str(int(g.date.min())) for j, g in last.groupby("jcd")}
    os.makedirs("snap", exist_ok=True)
    json.dump(dict(asof=str(f.date.max()), motor=M, acc=A, start=start, k=[K_TJ, K_T3], h=[H_TJ, H_T3]), open("snap/motor_pure.json", "w"), separators=(",", ":"))
    json.dump(C, open("snap/motor_pure_coef.json", "w"), separators=(",", ":"))
    print("done", f"{time.time() - t0:.0f}s")

if __name__ == "__main__":
    run()
