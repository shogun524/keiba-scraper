"""12/14: 選手ごとの決まり手の成績を展示後AIに入れる。
  1コースのとき: 逃げ率 k_nige / 捲られ率 k_makurare(1着を逃し、勝ったのがまくり・まくり差し) / 差され率 k_sasare
  2〜6コースのとき: まくり勝ち率 k_mak / まくり差し勝ち率 k_mz / 差し勝ち率 k_sa(出走数あたり)
  どれもその日より前の成績だけで、少ない出走は全体の平均に寄せる(1コースは15走ぶん、2〜6コースは40走ぶん)。
  レースの中の組み合わせ: 1コースの選手の 逃げ率・捲られ率・差され率(全艇に同じ値) / 3〜6コースの最大まくり率 /
  2コースの差し率 / 自分の攻め × 1コースの受け(att_x = 1コースの捲られ率×自分のまくり率 + 1コースの差され率×自分の差し率)
  2026年(学習に使っていない年)で確かめ、展示後AIの上乗せ(post2)に入れる(st_eval.py --kim)。
  本番用: python scripts/kimarite_rate.py --snap → snap/kima_racer.csv(選手ごとの、明日のレースで使う値)
"""
import sys

import numpy as np
import pandas as pd

KEY = ["date", "jcd", "rno"]
RATE = ["k_nige", "k_makurare", "k_sasare", "k_mak", "k_mz", "k_sa", "k_n1", "k_nout"]
NEW_KIM = RATE + ["r1_k_nige", "r1_k_makurare", "r1_k_sasare", "max_mak_out", "c2_sa", "att_x"]


def daily(path="data/result.csv"):
    """選手×日ごとの回数(その日を含む累計)"""
    r = pd.read_csv(path, usecols=["date", "jcd", "rno", "boat", "toban", "finish", "course", "kimarite"], low_memory=False)
    r = r[r["course"].between(1, 6)].copy()
    k = r["kimarite"].fillna(""); w = r["finish"] == 1
    r["c1"] = (r["course"] == 1).astype(int); r["out"] = (r["course"] >= 2).astype(int)
    r["nige"] = ((r.c1 == 1) & w).astype(int)
    r["makurare"] = ((r.c1 == 1) & ~w & k.isin(["まくり", "まくり差し"])).astype(int)
    r["sasare"] = ((r.c1 == 1) & ~w & (k == "差し")).astype(int)
    r["w_mak"] = ((r.out == 1) & w & (k == "まくり")).astype(int)
    r["w_mz"] = ((r.out == 1) & w & (k == "まくり差し")).astype(int)
    r["w_sa"] = ((r.out == 1) & w & (k == "差し")).astype(int)
    C = ["c1", "nige", "makurare", "sasare", "out", "w_mak", "w_mz", "w_sa"]
    d = r.groupby(["toban", "date"])[C].sum().sort_index()
    cs = d.groupby(level=0).cumsum().reset_index()
    g1, go = r[r.c1 == 1], r[r.out == 1]
    mu = {"nige": g1.nige.mean(), "makurare": g1.makurare.mean(), "sasare": g1.sasare.mean(),
          "w_mak": go.w_mak.mean(), "w_mz": go.w_mz.mean(), "w_sa": go.w_sa.mean()}
    return cs, mu


def rates(cs, mu):
    x = cs.copy(); K1, K2 = 15, 40
    x["k_nige"] = (x.nige + K1 * mu["nige"]) / (x.c1 + K1)
    x["k_makurare"] = (x.makurare + K1 * mu["makurare"]) / (x.c1 + K1)
    x["k_sasare"] = (x.sasare + K1 * mu["sasare"]) / (x.c1 + K1)
    x["k_mak"] = (x.w_mak + K2 * mu["w_mak"]) / (x.out + K2)
    x["k_mz"] = (x.w_mz + K2 * mu["w_mz"]) / (x.out + K2)
    x["k_sa"] = (x.w_sa + K2 * mu["w_sa"]) / (x.out + K2)
    x["k_n1"], x["k_nout"] = x.c1, x.out
    return x[["toban", "date"] + RATE]


def race_level(f):
    """レースの中の組み合わせ(1コースの受け・外の攻め)。コースは展示の進入(無ければ枠)"""
    f = f.copy()
    c = f["ex_course"].where(f["ex_course"].notna(), f["boat"]) if "ex_course" in f else f["boat"]
    f["_c"] = c
    one = f[f._c == 1].drop_duplicates(KEY).set_index(KEY)[["k_nige", "k_makurare", "k_sasare"]].add_prefix("r1_")
    f = f.drop(columns=[x for x in one.columns if x in f]).join(one, on=KEY)
    f["max_mak_out"] = f["k_mak"].where(f._c >= 3).groupby([f[k] for k in KEY]).transform("max")
    f["c2_sa"] = f["k_sa"].where(f._c == 2).groupby([f[k] for k in KEY]).transform("max")
    f["att_x"] = f["r1_k_makurare"] * f["k_mak"] + f["r1_k_sasare"] * f["k_sa"]
    return f.drop(columns=["_c"])


def attach_hist(f, path="data/result.csv"):
    """学習・確かめ用: 各レースの日より前の成績を付ける"""
    cs, mu = daily(path); st = rates(cs, mu).sort_values("date")
    st["toban"] = st["toban"].astype(float)
    f = f.drop(columns=[c for c in NEW_KIM if c in f]).copy()
    f["_i"] = np.arange(len(f)); f["toban"] = f["toban"].astype(float)
    x = pd.merge_asof(f[["_i", "date", "toban"]].sort_values("date"), st, on="date", by="toban", allow_exact_matches=False).set_index("_i").sort_index()
    for c in RATE:
        f[c] = x[c].values
    return race_level(f.drop(columns=["_i"]))


def attach_live(df, path="snap/kima_racer.csv"):
    """本番用: snap/kima_racer.csv(前日までの成績)を選手番号で付ける"""
    s = pd.read_csv(path)
    df = df.drop(columns=[c for c in NEW_KIM if c in df]).copy()
    df["_tb"] = pd.to_numeric(df["toban"], errors="coerce")
    df = df.merge(s.rename(columns={"toban": "_tb"}), on="_tb", how="left").drop(columns=["_tb"])
    return race_level(df)


def snapshot():
    cs, mu = daily(); x = cs.sort_values("date").groupby("toban").tail(1)
    st = rates(x, mu).drop(columns=["date"]).round(4)
    st.to_csv("snap/kima_racer.csv", index=False)
    print("snap/kima_racer.csv", len(st), "人 / 成績は", int(cs["date"].max()), "まで")


if __name__ == "__main__":
    if "--snap" in sys.argv:
        snapshot()
