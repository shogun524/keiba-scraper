"""12/10: F持ち(フライングを持っている選手)の特徴量。
f_now: 今期(5〜10月 / 11〜4月)に、その日より前に切ったFの数(出走表の「F1」「F2」にあたる)
f_days: 最後にFを切ってからの日数(2年より前・なしは999)
f_now_c: f_now を 0/1/2以上 にまとめたもの
"""
import numpy as np, pandas as pd

def period_start(d):
    d = pd.to_datetime(d.astype(str), format="%Y%m%d")
    y = d.dt.year - (d.dt.month <= 4).astype(int)
    m = np.where((d.dt.month >= 5) & (d.dt.month <= 10), 5, 11)
    return pd.to_datetime(dict(year=np.where(m == 5, d.dt.year, y), month=m, day=1)), d

def add_flying(df, fl):
    """df: date(YYYYMMDD int), toban を持つ表。fl: flying.csv(kind=F の行を使う)"""
    F = fl[fl.kind == "F"][["toban", "date"]].copy(); F["d"] = pd.to_datetime(F.date.astype(str), format="%Y%m%d")
    G = {t: np.sort(g.d.values) for t, g in F.groupby("toban")}
    ps, d = period_start(df["date"])
    now = np.zeros(len(df)); last = np.full(len(df), 999.0)
    tb = df["toban"].values; dv = d.values; pv = ps.values
    for i in range(len(df)):
        a = G.get(tb[i])
        if a is None or tb[i] != tb[i]: continue
        j = np.searchsorted(a, dv[i])          # その日より前のF
        if j == 0: continue
        k = np.searchsorted(a, pv[i]); now[i] = j - k
        last[i] = min(999.0, (dv[i] - a[j - 1]) / np.timedelta64(1, "D"))
    out = df.copy(); out["f_now"] = now; out["f_days"] = last; out["f_now_c"] = np.minimum(now, 2)
    return out
