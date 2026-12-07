"""sum理論の「直線か回り足か」を場ごとに選び直す(12/8)。
やり方: 展示前AIの1着率(2023〜24年で学習したもの。2025〜26年は学習に使っていない)に、sumの差(平均−自分)を足したとき、
  1着をどれだけ良く当てられるか(レースの中の対数損失)を、直線版・回り足版で比べる。
  sumの効き(係数)は2025年で決め、2026年で確かめる。両方の年で同じほうが良いときだけ、はっきり言える。
"""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb
from scipy.optimize import minimize_scalar
sys.path.insert(0, os.path.dirname(__file__))
from features import sum_theory, PRE, KEY
from sum_analysis import NAME
f = pd.read_parquet("data/feat.parquet")
f = f[(f["date"] >= 20250101) & f["finish"].notna() & f["tenji"].notna()].copy()
f["jcd"] = f["jcd"].astype("category")
m = lgb.Booster(model_file="models/pre_win.txt"); f["pre"] = m.predict(f[PRE].astype(float) if False else f[PRE])
f["pre"] = f["pre"] / f.groupby(KEY)["pre"].transform("sum")
f["jcd_i"] = f["jcd"].astype(int); f["yr"] = f["date"] // 10000
f["rid"] = f.groupby(KEY).ngroup()
def ll(d, beta, col):
    z = np.log(d["pre"].clip(1e-6)) + beta * d[col].fillna(0)
    e = np.exp(z - z.groupby(d["rid"]).transform("max")); p = e / e.groupby(d["rid"]).transform("sum")
    return -np.log(p[d["win"] == 1].clip(1e-9)).mean()
rows = []; pick = {}
for j, g in f.groupby("jcd_i"):
    res = {"場": NAME[j], "jcd": j}
    for k in ("str", "turn"):
        gg = sum_theory(g.copy(), {j: k}); col = "sv_" + k
        need = "ori_str" if k == "str" else "ori_turn"
        ok = gg.groupby("rid")[need].transform(lambda x: x.notna().all())
        gg = gg[ok]; gg[col] = -gg["sum_dev"]
        a, b = gg[gg.yr == 2025], gg[gg.yr == 2026]
        if a.rid.nunique() < 200 or b.rid.nunique() < 100: continue
        bt = minimize_scalar(lambda x: ll(a, x, col), bounds=(-5, 15), method="bounded").x
        res[k + "_R25"] = a.rid.nunique(); res[k + "_R26"] = b.rid.nunique(); res[k + "_効き"] = round(bt, 2)
        res[k + "_改善25"] = round(ll(a, 0, col) - ll(a, bt, col), 4); res[k + "_改善26"] = round(ll(b, 0, col) - ll(b, bt, col), 4)
    if "str_改善26" in res and "turn_改善26" in res:
        s25 = "str" if res["str_改善25"] >= res["turn_改善25"] else "turn"; s26 = "str" if res["str_改善26"] >= res["turn_改善26"] else "turn"
        res["2025で良い"] = "直線" if s25 == "str" else "回り足"; res["2026で良い"] = "直線" if s26 == "str" else "回り足"
        tot = {k: res[k + "_改善25"] * res[k + "_R25"] + res[k + "_改善26"] * res[k + "_R26"] for k in ("str", "turn")}
        pick[j] = max(tot, key=tot.get); res["採用"] = "直線" if pick[j] == "str" else "回り足"; res["両年一致"] = s25 == s26
    rows.append(res)
R = pd.DataFrame(rows); pd.set_option("display.width", 250)
old = {int(k): v for k, v in json.load(open("data/sum_pick.json")).items()}
R["前の採用"] = R.jcd.map(lambda j: {"str": "直線", "turn": "回り足"}.get(old.get(j), "-"))
print(R[["場", "前の採用", "採用", "両年一致", "2025で良い", "2026で良い", "str_改善25", "turn_改善25", "str_改善26", "turn_改善26", "str_効き", "turn_効き", "str_R26", "turn_R26"]].to_string(index=False))
json.dump({str(k): v for k, v in pick.items()}, open("/tmp/sum_pick_new.json", "w"), indent=1)
