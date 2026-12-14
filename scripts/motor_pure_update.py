"""モーターの素質指数(直近重視: 古い走りの重みを着15走・展示10走ごとに半分)を、サイトの日ごとのデータ(day_YYYY-MM-DD.json)から毎日足し込む(12/14夜)。
常駐ループの起動時に呼ぶ。前日までの、まだ足していない日だけを足す(今日の分は足さない = 前日までのデータだけで作る)。
係数(選手の力・場×コース・体重チルト)は snap/motor_pure_coef.json(motor_pure.py が作る)を固定で使う。
新モーターに替わった場(その日の場のモーター2連率の平均が5未満)は、その場の合計を0から数え直す。
使い方: python scripts/motor_pure_update.py <day_*.json のあるフォルダ>
"""
import sys, os, glob, json, datetime as dt
import numpy as np

SNAP, COEF = "snap/motor_pure.json", "snap/motor_pure_coef.json"

def fnum(v):
    try:
        v = float(v); return v if v == v else None
    except (TypeError, ValueError):
        return None

def race_rows(R, C):
    """1レースの (モーター番号, 展示の残り or None, 3着内の残り or None)"""
    B = sorted(R.get("boats") or [], key=lambda x: x["b"])
    if len(B) != 6: return []
    res = R.get("res") or {}
    crs = res.get("course") or []
    cmap = {int(b): i + 1 for i, b in enumerate(crs) if str(b).isdigit()}   # 艇番 → 実際のコース
    fin = {}
    for o in res.get("order") or []:
        if str(o.get("f", "")).isdigit(): fin[int(o["b"])] = int(o["f"])
    j = int(R["j"])
    def zvals(key):
        v = [fnum(x.get(key)) for x in B]; ok = [x for x in v if x is not None]
        m = sum(ok) / len(ok) if ok else 0.0
        return [m if x is None else x for x in v]
    Z = np.array([zvals("wt"), zvals("wg"), zvals("tl")]).T          # 体重, 展示時の体重, チルト
    out = {}
    for tg in ("tj", "t3"):
        c = C[tg]
        if tg == "tj":
            y = [fnum(x.get("tj")) for x in B]
            if any(v is None or not (6.3 <= v <= 7.4) for v in y): continue
        else:
            if len(fin) != 6: continue
            y = [1.0 if fin[x["b"]] <= 3 else 0.0 for x in B]
        y = np.array(y); y = y - y.mean()
        pr = np.array([c["racer"].get(str(int(x.get("tb") or 0)), 0.0) + c["vc"][(j - 1) * 6 + cmap.get(x["b"], x["b"]) - 1] for x in B]) + Z @ np.array(c["z"])
        out[tg] = y - (pr - pr.mean())
    rows = []
    for i, x in enumerate(B):
        if x.get("mno") is None: continue
        rows.append((str(int(x["mno"])), out["tj"][i] if "tj" in out else None, out["t3"][i] if "t3" in out else None))
    return rows

def main(folder):
    S = json.load(open(SNAP)); C = json.load(open(COEF))
    asof = S["asof"]; today = (dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))).strftime("%Y%m%d")
    files = sorted(glob.glob(os.path.join(folder, "day_*.json")))
    done = []
    for fp in files:
        d = os.path.basename(fp)[4:14].replace("-", "")
        if not (asof < d < today): continue
        D = json.load(open(fp))
        races = D.get("races") or []
        if not races or not any((r.get("res") or {}).get("order") for r in races): continue
        by_j = {}
        for R in races: by_j.setdefault(str(int(R["j"])), []).append(R)
        for j, RR in by_j.items():
            mo = [fnum(x.get("mo")) for R in RR for x in R.get("boats") or []]; mo = [v for v in mo if v is not None]
            st = S["start"].get(j, "0")
            if mo and sum(mo) / len(mo) < 5 and (dt.datetime.strptime(d, "%Y%m%d") - dt.datetime.strptime(st, "%Y%m%d")).days > 60:
                S["acc"][j] = {}; S["start"][j] = d   # 新モーター
            A = S["acc"].setdefault(j, {}); day = {}
            for R in RR:
                for mno, rt, r3 in race_rows(R, C):
                    z = day.setdefault(mno, [0.0, 0, 0.0, 0])
                    if rt is not None: z[0] += float(rt); z[1] += 1
                    if r3 is not None: z[2] += float(r3); z[3] += 1
            htj, ht3 = S.get("h", [10.0, 15.0])
            for mno, z in day.items():   # 直近重視: その日の走数ぶん古い合計の重みを減らしてから足す
                a = A.setdefault(mno, [0.0, 0.0, 0.0, 0.0, 0])
                if len(a) == 4: a.append(int(a[3]))
                fj, f3 = 0.5 ** (z[1] / htj), 0.5 ** (z[3] / ht3)
                a[0] = a[0] * fj + z[0]; a[1] = a[1] * fj + z[1]; a[2] = a[2] * f3 + z[2]; a[3] = a[3] * f3 + z[3]; a[4] += z[3]
        S["asof"] = d; done.append(d)
    if not done:
        print("motor_pure: 足す日なし", asof); return
    ktj, kt3 = S.get("k", [8.0, 30.0])
    S["motor"] = {j: {m: [round(a[0] / (a[1] + ktj), 4), round(a[2] / (a[3] + kt3), 4), int(a[4] if len(a) > 4 else a[3])] for m, a in A.items()} for j, A in S["acc"].items()}
    for A in S["acc"].values():
        for m in A: A[m] = [round(A[m][0], 5), round(A[m][1], 4), round(A[m][2], 5), round(A[m][3], 4)] + A[m][4:5]
    json.dump(S, open(SNAP, "w"), separators=(",", ":"))
    print("motor_pure: 足した日", done)

if __name__ == "__main__":
    main(sys.argv[1])
