"""その日のボートレースを予測してページを作る。
  展示前AI: 番組表(mbrace B) + 前日までの成績(snap/)
  展示後AI: さらに BOATCAST の直前情報(展示タイム・スタ展・体重・チルト)とオリ展・sum理論
使い方: python scripts/predict_day.py 2026-12-06 site/boat   (BOATCASTの取得は --fetch のときだけ)
"""
import os, sys, json, re, time, datetime as dt, urllib.request
import numpy as np, pandas as pd, lightgbm as lgb, unicodedata
sys.path.insert(0, os.path.dirname(__file__))
from features import PRE, POST_T, KEY, in_race, post_features, sum_theory
from parse_mbrace import parse_b, read
from parse_bc import parse_tkz, parse_ori
from fetch_boatcast import get as _get_slow, H, UA as UA_H


def get(url):
    """12/8: 常駐用に速く(待ちは6秒、取り直し1回まで)。前は20秒×3回で、遅いファイルがあると1回の更新が長くなっていた"""
    for t in range(2):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA_H), timeout=6) as r:
                b = r.read().decode("utf-8", "replace")
            return b if b.startswith("data=") else ""
        except urllib.error.HTTPError as e:
            if e.code == 404: return ""
        except Exception:
            pass
    return ""

NAME = {1:"桐生",2:"戸田",3:"江戸川",4:"平和島",5:"多摩川",6:"浜名湖",7:"蒲郡",8:"常滑",9:"津",10:"三国",11:"びわこ",12:"住之江",
        13:"尼崎",14:"鳴門",15:"丸亀",16:"児島",17:"宮島",18:"徳山",19:"下関",20:"若松",21:"芦屋",22:"福岡",23:"唐津",24:"大村"}
JST = dt.timezone(dt.timedelta(hours=9))

def mb_get(url, timeout=40):
    """12/11: mbrace は Python の urllib だと 403 になることがあるので curl で取る(だめなら urllib)"""
    import subprocess
    try:
        r = subprocess.run(["curl", "-sfL", "--max-time", str(timeout), "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36", url], capture_output=True, timeout=timeout + 5)
        if r.returncode == 0 and r.stdout: return r.stdout
    except Exception:  # noqa: BLE001
        pass
    try:
        return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120", "Accept": "*/*"}), timeout=timeout).read()
    except Exception:  # noqa: BLE001
        return None


def program(day):
    os.makedirs("live", exist_ok=True)
    p = f"raw/B/{day:%Y}/b{day:%y%m%d}.lzh"
    # 12/19: GPのように前日の結果で番組が決まる場は「この場のデータ更新は、いましばらくお待ちください」のまま出ることがある
    #   (大村が丸ごと抜けた)。そういう場があるあいだは5分おきに取り直し、場が増えたら置き換える
    nv = lambda path: len({r["jcd"] for r in parse_b(read(path), "")})
    wait = lambda path: "いましばらくお待ちください" in read(path)
    if not os.path.exists(p) or (wait(p) and time.time() - os.path.getmtime(p) > 300):
        url = f"https://www1.mbrace.or.jp/od2/B/{day:%Y%m}/b{day:%y%m%d}.lzh"
        b = mb_get(url)
        if not b or len(b) < 100 or b[:2] == b"<!":
            if not os.path.exists(p): raise SystemExit(f"番組表がまだ出ていません: {url}")
            os.utime(p)
        else:
            os.makedirs(os.path.dirname(p), exist_ok=True); tmp = p + ".new"; open(tmp, "wb").write(b)
            if not os.path.exists(p) or nv(tmp) > nv(p): os.replace(tmp, p); print("番組表を取り直しました", nv(p), "場")
            else: os.remove(tmp); os.utime(p)
    return pd.DataFrame(parse_b(read(p), f"{day:%Y%m%d}"))

def yosen_live(day, prog):
    """12/11: 予選突破理論(scripts/yosen.py)。今日開催の各節について、節の初日の番組表から予選突破の確率を出す(1日1回だけ計算して live/ に残す)
    → {場: {"d0": 初日, "k": 突破しそうな人数(確率の合計), "r": {登番: [確率, AIの順位, 勝率の順位, 名前]}}}"""
    cp = f"live/yosen_{day:%Y%m%d}.json"
    if os.path.exists(cp): return json.load(open(cp))
    import yosen
    m = lgb.Booster(model_file="models/yosen.txt")
    H = pd.read_csv("snap/yosen_hist.csv"); HL = pd.read_csv("snap/yosen_hist_loc.csv")
    out = {}
    for jcd, g in prog.groupby("jcd"):
        try:
            t = str(g["title"].iloc[0]); mm = re.search(r"(\d+)日目", t); n = int(mm.group(1)) if mm else (1 if "初日" in t else None)
            if not n: continue
            d0 = day - dt.timedelta(days=n - 1)
            P0 = g if n == 1 else program(d0)
            P0 = P0[P0["jcd"].astype(int) == int(jcd)].copy()
            if not len(P0): continue
            for c in ["nat_win", "nat_2r", "loc_win", "loc_2r", "age", "bweight", "motor_2r", "boat_2r"]: P0[c] = pd.to_numeric(P0[c], errors="coerce")
            X = yosen.build(P0)
            X = X.drop(columns=[c for c in X.columns if c.startswith("hist")]).merge(H, on="toban", how="left").merge(HL[HL.jcd == int(jcd)].drop(columns="jcd"), on="toban", how="left")
            for nm in ("hist", "hist_loc"):
                X[nm + "_n"] = X[nm + "_n"].fillna(0); X[nm + "_rate"] = (X[nm + "_s"].fillna(0) + 2 * 0.35) / (X[nm + "_n"] + 2)
            X["p"] = m.predict(X[yosen.FEATS]); X["rk_p"] = X["p"].rank(ascending=False, method="first")
            nm = P0.drop_duplicates("toban").set_index("toban")["name"].to_dict()
            out[str(int(jcd))] = {"d0": f"{d0:%m/%d}", "k": int(round(X["p"].sum())), "n": len(X),
                                  "r": {str(int(r.toban)): [round(float(r.p), 3), int(r.rk_p), int(r.rk_nat), str(nm.get(r.toban, ""))] for r in X.itertuples()}}
        except (Exception, SystemExit) as e:  # noqa: BLE001
            print("[WARN] 予選突破:", jcd, e)
    json.dump(out, open(cp, "w"), ensure_ascii=False)
    return out


def attach_snap(df):
    for name, keys in [("r", ["toban"]), ("rb", ["toban", "boat"]), ("rj", ["toban", "jcd"]), ("jb", ["jcd", "boat"])]:
        df = df.merge(pd.read_csv(f"snap/{name}.csv"), on=keys, how="left")
    df["cls_n"] = df["cls"].map({"A1": 4, "A2": 3, "B1": 2, "B2": 1})
    rc = df["race_class"].fillna("")
    df["rc_final"] = rc.str.contains("優勝").astype(int); df["rc_sel"] = rc.str.contains("選抜|特選|準優|選出|ドリーム|特賞").astype(int)
    for c in ["nat_win", "nat_2r", "loc_win", "motor_2r", "boat_2r", "cls_n", "r_win", "r_top3", "r_st_v", "rb_win"]:
        df = in_race(df, c, asc=(c == "r_st_v"))
    return attach_mi(df)

def attach_mi(df):
    """モーター指数・調子指数(snap/motor_index.json)。新モーターに替わった場(場の平均モーター2連率がほぼ0)は0から"""
    try: S = json.load(open("snap/motor_index.json"))
    except Exception: S = {"motor": {}, "racer": {}}
    newm = df.groupby("jcd")["motor_2r"].transform("mean") < 5
    m = [((S["motor"].get(str(int(j))) or {}).get(str(int(x))) if pd.notna(x) else None) for j, x in zip(df["jcd"], df["motor"])]
    r = [S["racer"].get(str(int(t))) if pd.notna(t) else None for t in df["toban"]]
    df["mi_top3"] = [v[0] if v else 0.0 for v in m]; df["mi_win"] = [v[1] if v else 0.0 for v in m]; df["mi_n"] = [v[2] if v else 0 for v in m]
    df.loc[newm, ["mi_top3", "mi_win", "mi_n"]] = 0
    df["fi_top3"] = [v[0] if v else 0.0 for v in r]; df["fi_win"] = [v[1] if v else 0.0 for v in r]; df["fi_n"] = [v[2] if v else 0 for v in r]
    for c in ("mi_top3", "fi_top3"):
        g = df.groupby(KEY)[c]; df[c + "_rk"] = g.rank(ascending=False, method="min"); df[c + "_dev"] = df[c] - g.transform("mean")
    # 12/15: 新しいモーター素質指数(選手の力・相性を抜き、直近重視)。snap/motor_pure.json の [展示(秒,マイナスほど速い), 3着内の上乗せ, 走数]。AI(post2)の特徴量
    try: MP = json.load(open("snap/motor_pure.json"))["motor"]
    except Exception: MP = {}
    v = [((MP.get(str(int(j))) or {}).get(str(int(x))) if pd.notna(x) else None) for j, x in zip(df["jcd"], df["motor"])]
    df["mp_tj"] = [-v_[0] if v_ else 0.0 for v_ in v]; df["mp_t3"] = [v_[1] if v_ else 0.0 for v_ in v]; df["mp_n"] = [float(v_[2]) if v_ else 0.0 for v_ in v]
    for c in ("mp_tj", "mp_t3"):
        g = df.groupby(KEY)[c]; df[c + "_dev"] = df[c] - g.transform("mean"); df[c + "_rk"] = g.rank(ascending=False, method="min")
    return df

def parse_official(t):
    """公式(boatrace.jp)の直前情報ページ → BOATCASTのtkzと同じ形 {艇: {tenji, adj, weight, tilt, ex_course, ex_st, ex_f}}。
    12/6夜に調べたら、展示タイムは公式のほうがBOATCASTより2〜3分早く出る(締切の16〜20分前)"""
    out = {}
    for blk in re.findall(r'<tbody class="is-fs12\s*">(.*?)</tbody>', t, re.S):
        b = re.search(r'is-boatColor(\d) is-fs14" rowspan="4">(\d)<', blk)
        tds = re.findall(r'<td rowspan="(\d)">\s*([^<]*?)\s*</td>', blk)
        if not b or len(tds) < 4: continue
        v = [x[1].replace("kg", "").replace("&nbsp;", "").strip() for x in tds]
        f = lambda x: float(x) if re.fullmatch(r"-?\d*\.?\d+", x or "") else None
        # 並び: 体重(2), 展示タイム(4), チルト(4), プロペラ(4), 調整重量(2)
        out[int(b.group(2))] = dict(weight=f(v[0]), tenji=f(v[1]), tilt=f(v[2]), adj=f(v[-1]) or 0)
    if not out or not any(x.get("tenji") for x in out.values()): return {}
    i = t.find("スタート展示")
    for c, (bn, st) in enumerate(re.findall(r'table1_boatImage1Number[^>]*>(\d)</span>.*?table1_boatImage1Time[^>]*>\s*([^<]*)<', t[i:], re.S)[:6]):
        bn = int(bn); st = st.strip()
        if bn in out:
            out[bn].update(ex_course=c + 1, ex_st=f(re.sub(r"^[FL]", "", st)) if re.search(r"\d", st) else None, ex_f=1 if st[:1] in ("F", "L") else 0)
    if sum(v.get("ex_f", 0) for v in out.values()) >= 3:   # 書きかけ(Fだらけ)のときはスタ展を使わない(あとでBOATCASTで入る)
        for v in out.values():
            for k in ("ex_course", "ex_st", "ex_f"): v.pop(k, None)
    return out

def get_official(jcd, rno, ymd):
    try:
        req = urllib.request.Request(f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={rno}&jcd={jcd:02d}&hd={ymd}",
                                     headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36", "Accept-Language": "ja"})
        return urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "ignore")
    except Exception:
        return ""

def bc_live(df, day, fetch):
    """BOATCASTの直前情報とオリ展。取れたレースだけ埋まる。live/ に保存して使い回す"""
    os.makedirs("live", exist_ok=True)
    path = f"live/bc_{day:%Y%m%d}.json"
    cache = json.load(open(path)) if os.path.exists(path) else {}
    now = dt.datetime.now(JST)
    if fetch:
        todo = []
        for (jcd, rno), g in df.groupby(["jcd", "rno"]):
            k = f"{jcd}_{rno}"
            if k in cache and cache[k].get("ori_done"): continue
            dl = g["deadline"].iloc[0]
            if isinstance(dl, str):   # 締切の50分前から(展示はふつう25〜30分前)
                t = dt.datetime.combine(day, dt.time(*map(int, dl.split(":"))), JST)
                if now < t - dt.timedelta(minutes=50): continue
                if k in cache and (now > t + dt.timedelta(minutes=2) or (now > t and (cache[k].get("n") or 0) >= 5)): continue   # 12/8: 締切を過ぎたら取り直さない(更新を速く)
            todo.append((int(jcd), int(rno)))
        ymd = f"{day:%Y%m%d}"
        dlm = {}; nbm = {}
        for (jcd, rno), g in df.groupby(["jcd", "rno"]):
            dl = g["deadline"].iloc[0]; nbm[(int(jcd), int(rno))] = int(g["boat"].nunique())
            if isinstance(dl, str): dlm[(int(jcd), int(rno))] = dt.datetime.combine(day, dt.time(*map(int, dl.split(":"))), JST)
        ntj = lambda T: sum(1 for kk, v in (T or {}).items() if kk != "_off" and isinstance(v, dict) and v.get("tenji"))
        def one(jr):
            jcd, rno = jr; j = f"{jcd:02d}"; nb = nbm.get(jr, 6)
            tkz = get(f"{H}/hp_txt/{j}/bc_j_tkz_{ymd}_{j}_{rno:02d}.txt")
            T = parse_tkz(tkz) if tkz else {}
            if ntj(T) < nb:   # BOATCASTにまだ無い・または途中(12/8: 5艇しか入っていないことがあった)なら公式も見る。締切の30分前から
                t = dlm.get((jcd, rno))
                if t is None or now >= t - dt.timedelta(minutes=35):
                    # 12/8: 公式は返事に10秒ほどかかるので、横で取り続けている official_poller.py の結果を読む(なければその場で取る)
                    try:
                        T2 = {int(b): v for b, v in ((json.load(open(f"live/off_{ymd}.json")).get(f"{jcd}_{rno}") or {}).get("tkz") or {}).items()}
                    except Exception:
                        T2 = None
                    if T2 is None: T2 = parse_official(get_official(jcd, rno, ymd))
                    if ntj(T2) > ntj(T):
                        if T:   # BOATCASTにある艇はそのまま、足りない艇だけ公式から
                            for b, v in T2.items():
                                if not (T.get(b) or {}).get("tenji"): T[b] = v
                        else:
                            T = T2
                        T["_off"] = 1
            ori = get(f"{H}/txt/{j}/bc_oriten_{ymd}_{j}_{rno:02d}.txt") if T else ""
            return jr, T, ori
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(16) as ex:   # 同時に取りにいって、出たらすぐ拾う
            for (jcd, rno), T, ori in ex.map(one, todo):
                O = parse_ori(ori) if ori else {}
                off = bool(T.pop("_off", 0)) if T else False   # 公式から取ったときは、BOATCASTに出るまで取り直す
                nb = nbm.get((jcd, rno), 6); old = cache.get(f"{jcd}_{rno}") or {}
                if ntj(T) < ntj(old.get("tkz")): T = old["tkz"]   # 前より欠けた取り方なら前のを使う
                if T and any(v.get("tenji") for v in T.values()):
                    full = ntj(T) >= nb and (len(O) >= nb or jcd in (3, 9))   # 全艇そろうまでは毎回取り直す
                    cache[f"{jcd}_{rno}"] = {"tkz": T, "ori": O or old.get("ori") or {}, "ori_done": full and not off, "n": ntj(T),
                                             "at": (cache.get(f"{jcd}_{rno}") or {}).get("at") or now.strftime("%H:%M"), "src": "公式" if off else "BC"}
        json.dump(cache, open(path, "w"), ensure_ascii=False)
    rows = []
    for k, v in cache.items():
        jcd, rno = map(int, k.split("_"))
        for b, t in v["tkz"].items():
            rows.append(dict(jcd=jcd, rno=rno, boat=int(b), **t, **(v["ori"].get(b) or v["ori"].get(str(b)) or {})))
    if rows:
        df = df.merge(pd.DataFrame(rows), on=["jcd", "rno", "boat"], how="left")
        for c in ("tenji", "adj", "weight", "tilt", "ex_course", "ex_st", "ex_f"):
            if c not in df.columns: df[c] = np.nan
    return df, {k: v.get("at") for k, v in cache.items()}

def parse_odds(o3, o2, o1):
    """BOATCASTのオッズ(bc_smt_od3/od2/od1)→ {"3t": {"1-2-3": 7.9,...}, "3f":{}, "2t":{}, "2f":{}, "wide":{"1-2":[lo,hi]}, "tan":{}, "fuku":{}}"""
    num = lambda x: (float(x) if x not in ("", "0", "-") else None) if x is not None else None
    out = {"3t": {}, "3f": {}, "2t": {}, "2f": {}, "wide": {}, "tan": {}, "fuku": {}}
    def rows(t): return [l.split("\t") for l in t.split("\n")[2:] if l.strip()] if t and t.startswith("data=") else []
    for i, r in enumerate(rows(o3)[:6]):
        a = i + 1; v = r[1:]; k = 0
        for b in range(1, 7):
            for c in range(1, 7):
                if len({a, b, c}) < 3: continue
                if k < len(v) and num(v[k]): out["3t"][f"{a}-{b}-{c}"] = num(v[k])
                k += 1
    R2 = rows(o2)
    for i, r in enumerate(R2[:6]):
        a = i + 1; v = r[1:]; k = 0
        for b in range(1, 7):
            if b == a: continue
            if k < len(v) and num(v[k]): out["2t"][f"{a}-{b}"] = num(v[k])
            k += 1
    pairs = [(a, b) for a in range(1, 7) for b in range(a + 1, 7)]
    trios = [(a, b, c) for a in range(1, 7) for b in range(a + 1, 7) for c in range(b + 1, 7)]
    if len(R2) >= 7:
        for (a, b), x in zip(pairs, R2[6]):
            if num(x): out["2f"][f"{a}-{b}"] = num(x)
    R1 = rows(o1)
    if len(R1) >= 4:
        for t, x in zip(trios, R1[0]):
            if num(x): out["3f"][f"{t[0]}-{t[1]}-{t[2]}"] = num(x)
        w = [x for x in R1[1] if x != "～"]
        for k, (a, b) in enumerate(pairs):
            if 2 * k + 1 < len(w) and num(w[2 * k]): out["wide"][f"{a}-{b}"] = [num(w[2 * k]), num(w[2 * k + 1])]
        for i, x in enumerate(R1[2][:6]):
            if num(x): out["tan"][str(i + 1)] = num(x)
        for i, x in enumerate(R1[3][:6]):
            if num(x): out["fuku"][str(i + 1)] = num(x)
    return out

def odds_live(df, day, fetch):
    """締切60分前〜締切のレースだけ、BOATCASTからオッズを取る(締切後は最後に取った値を残す)"""
    path = f"live/odds_{day:%Y%m%d}.json"
    cache = json.load(open(path)) if os.path.exists(path) else {}
    if not cache:   # 12/7: 常駐を起動し直しても、サイトに出しているオッズ(終わったレースも)を引き継ぐ
        try:
            site = os.environ.get("BOAT_SITE")
            for cand in ([f"{site}/day_{day:%Y-%m-%d}.json", f"{site}/data.json"] if site else []):
                if os.path.exists(cand):
                    dd = json.load(open(cand))
                    if dd.get("date") == f"{day:%Y-%m-%d}":
                        for r in dd.get("races", []):
                            if r.get("od"): cache[f"{r['j']}_{r['r']}"] = r["od"]
                        break
        except Exception:  # noqa: BLE001
            pass
    if not fetch: return cache
    now = dt.datetime.now(JST); ymd = f"{day:%Y%m%d}"
    todo = []
    for (jcd, rno), g in df.groupby(["jcd_i", "rno"]):
        dl = g["deadline"].iloc[0]
        if not isinstance(dl, str): continue
        t = dt.datetime.combine(day, dt.time(*map(int, dl.split(":"))), JST)
        k = f"{int(jcd)}_{int(rno)}"
        if t - dt.timedelta(minutes=60) <= now <= t + dt.timedelta(minutes=3): todo.append((int(jcd), int(rno)))
        elif t + dt.timedelta(minutes=3) < now <= t + dt.timedelta(minutes=12) and not (cache.get(k) or {}).get("fin"):
            todo.append((int(jcd), int(rno)))   # 締切直後の確定オッズ(BOATCASTはレースが終わるとオッズのファイルを空にするので、それまでに)
    def one(jr):
        j = f"{jr[0]:02d}"; r = f"{jr[1]:02d}"
        return jr, parse_odds(get(f"{H}/txt/{j}/bc_smt_od3_{ymd}_{j}_{r}.txt"), get(f"{H}/txt/{j}/bc_smt_od2_{ymd}_{j}_{r}.txt"), get(f"{H}/txt/{j}/bc_smt_od1_{ymd}_{j}_{r}.txt"))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        for (jcd, rno), od in ex.map(one, todo):
            if od["3t"]:
                od["at"] = now.strftime("%H:%M"); dl = df.loc[(df["jcd_i"] == jcd) & (df["rno"] == rno), "deadline"].iloc[0]
                if isinstance(dl, str) and now > dt.datetime.combine(day, dt.time(*map(int, dl.split(":"))), JST) + dt.timedelta(minutes=3): od["fin"] = 1
                cache[f"{jcd}_{rno}"] = od
    json.dump(cache, open(path, "w"))
    return cache

GRADE_MAP = {"SG": "SG", "G1": "G1", "PG1": "G1", "G2": "G2", "G3": "G3", "IP": "一般"}

def guess_grade(title):
    """開催一覧が取れないとき(翌日分など)に大会名からグレードを推定"""
    t = unicodedata.normalize("NFKC", title or "")
    t = re.sub(r"\s*\d+日目$", "", t)
    if re.search(r"BTS|ボートピア|ミニボートピア|オラレ", t): return "一般"   # 場外発売所の記念・冠協賛は一般戦
    # 各場の周年記念(G1)の名前
    if re.search(r"赤城雷神杯|戸田プリムローズ|江戸川大賞|トーキョー・ベイ・カップ|ウェイキーカップ|浜名湖賞|竹島特別|トコタンキング|ツッキー王座|北陸艇王|びわこ大賞|太閤賞|センプルカップ|大渦大賞|京極賞|児島キングカップ|宮島チャンピオンカップ|徳山クラウン|競帝王|全日本覇者|全日本王座|福岡チャンピオンカップ|全日本王者|海の王者", t): return "G1"
    if re.search(r"ヤングダービー|レディースチャンピオン|マスターズチャンピオン|クイーンズクライマックス|BBC", t): return "G1"
    if re.search(r"グランプリ|クラシック|オールスター|グラチャン|オーシャンカップ|メモリアル|ダービー|チャレンジカップ|SG", t): return "SG"
    if re.search(r"周年|地区選|ダイヤモンド|ゴールデンレース|G1", t): return "G1"
    if re.search(r"モーターボート大賞|MB大賞|レディースオールスター|全日本王座", t): return "G2"
    if re.search(r"オールレディース|ヴィーナス|ビーナス|マスターズリーグ|企業杯|イースタンヤング|ウエスタンヤング|キングカップ|Ｇ３|G3", t): return "G3"
    return "一般"

def holding(day, fetch):
    """BOATCASTの開催一覧(getHoldingList2): 場ごとのグレード・大会名・何日目"""
    path = f"live/hold_{day:%Y%m%d}.json"
    if fetch and not os.path.exists(path):
        try:
            b = urllib.request.urlopen(urllib.request.Request(f"{H}/api_txt/getHoldingList2_{day:%Y%m%d}.json", headers=UA_H), timeout=30).read()
            d = json.loads(b.decode("utf-8"))
            out = {int(v["RaceStudiumNo"]): dict(gr=GRADE_MAP.get(v.get("RaceGrade"), "一般"), title=unicodedata.normalize("NFKC", v.get("HoldingTitle") or ""),
                                                  day=unicodedata.normalize("NFKC", v.get("DailyTitle") or "").replace(" ", ""), lady=v.get("RaceKbn") == 2,
                                                  night=v.get("NighterFlag")) for v in d.get("return_info", [])}
            if out: json.dump(out, open(path, "w"), ensure_ascii=False)
        except Exception as e:
            print("[WARN] 開催一覧", e)
    try:
        return {int(k): v for k, v in json.load(open(path)).items()}
    except (OSError, ValueError):
        pass
    # 翌日分の開催一覧はまだ出ていないことが多い → 前日の同じ場(同じ節の続き)のグレードを使う
    prev = day - dt.timedelta(days=1)
    if fetch: holding(prev, True) if not os.path.exists(f"live/hold_{prev:%Y%m%d}.json") and prev >= dt.date.today() - dt.timedelta(days=1) else None
    try:
        P = {int(k): v for k, v in json.load(open(f"live/hold_{prev:%Y%m%d}.json")).items()}
        return {k: dict(v, day="") for k, v in P.items() if v.get("day") not in ("最終日",)}
    except (OSError, ValueError):
        return {}

def parse_rs(rs1, rs2):
    """結果(bc_rs1: 着順・ST・決まり手・天候 / bc_rs2: 払戻)"""
    out = {"order": [], "st": {}, "kimarite": "", "weather": "", "pay": []}
    L = [l.split("\t") for l in (rs1 or "").split("\n")[2:] if l.strip()]
    Z = str.maketrans("１２３４５６７８９０", "1234567890")
    for c in L[:6]:
        if len(c) >= 3 and c[1].strip().isdigit():
            out["order"].append(dict(f=c[0].translate(Z).strip(), b=int(c[1]), nm=c[2].replace("　", " ").split()[0] + (c[2].replace("　", " ").split()[1] if len(c[2].replace("　", " ").split()) > 1 else ""), t=(c[3] if len(c) > 3 else "").strip()))
    for c in L[6:12]:
        if len(c) >= 2 and c[0].strip().isdigit():
            out["st"][c[0].strip()] = (c[2].strip() if len(c) > 2 else "") + c[1].strip()
            if len(c) > 3 and c[3].strip(): out["kimarite"] = c[3].strip()
    if len(L) > 12: out["course"] = [x for x in L[12] if x.strip()]
    if len(L) > 13: out["weather"] = " ".join(x for x in L[13] if x.strip())
    P = [l.split("\t") for l in (rs2 or "").split("\n")[2:] if l.strip()]
    lab = ["2連単", "2連複", "3連単", "3連複", "拡連複", "拡連複", "拡連複"]
    for i, c in enumerate(P[:7]):
        c = [x.strip() for x in c if x.strip()]
        if "円" not in c: continue
        k = c.index("円"); nums = [x for x in c[:k - 1] if x.isdigit()]
        sep = "=" if "=" in c[:k] else "-"
        out["pay"].append(dict(bt=lab[i], c=sep.join(nums) if lab[i] != "3連複" else "=".join(nums), y=int(c[k - 1].replace(",", "")), pop=int(c[k + 1]) if len(c) > k + 1 and c[k + 1].isdigit() else None))
    return out if out["order"] else None

def results_live(df, day, fetch):
    path = f"live/res_{day:%Y%m%d}.json"
    cache = json.load(open(path)) if os.path.exists(path) else {}
    if not fetch: return cache
    now = dt.datetime.now(JST); ymd = f"{day:%Y%m%d}"
    tried = cache.pop("_tried", {}) if isinstance(cache.get("_tried"), dict) else {}
    todo = []
    for (jcd, rno), g in df.groupby(["jcd_i", "rno"]):
        k = f"{int(jcd)}_{int(rno)}"
        if k in cache and cache[k].get("pay"): continue
        dl = g["deadline"].iloc[0]
        if not isinstance(dl, str): continue
        t = dt.datetime.combine(day, dt.time(*map(int, dl.split(":"))), JST)
        if now < t + dt.timedelta(minutes=4): continue
        if time.time() - tried.get(k, 0) < (60 if now < t + dt.timedelta(minutes=30) else 600): continue   # 12/7: 取れないレースを毎回取り直さない
        todo.append((int(jcd), int(rno), k))
    def one(x):
        j = f"{x[0]:02d}"; r = f"{x[1]:02d}"
        return x[2], parse_rs(get(f"{H}/txt/{j}/bc_rs1_{ymd}_{j}_{r}.txt"), get(f"{H}/txt/{j}/bc_rs2_{ymd}_{j}_{r}.txt"))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        for k, res in ex.map(one, todo):
            tried[k] = time.time()
            if res: cache[k] = res
    out = dict(cache); cache["_tried"] = tried
    json.dump(cache, open(path, "w"), ensure_ascii=False)
    return out

def racer_lead(g0, jcd):
    """1人の選手の、自分のコース1〜6ごとの先頭艇別(2着・3着の回数)。jcd は当地の絞り込み用"""
    if g0 is None or not len(g0): return {}
    RB = {}
    for c, g in g0.groupby("course"):
        c = int(c)
        F = {"y1": g, "n10": g.tail(10), "loc": g[g.jcd == jcd], "lady": g[g.cat == 1], "G": g[g.cat == 2], "ip": g[g.cat == 0]}
        L = {}
        for fk, x in F.items():
            if not len(x): continue
            x = x[x.wc != c]; wc = x.wc.values.astype(int); fn = x.fin.values; wk = x.wk.values
            D = {}
            for kk in (0, 1, 2, 3, 4):
                m = np.ones(len(x), bool) if kk == 0 else (wk == kk)
                n = np.bincount(wc[m], minlength=7); n2 = np.bincount(wc[m & (fn == 2)], minlength=7); n3 = np.bincount(wc[m & (fn == 3)], minlength=7)
                E = {str(k): [int(n[k]), int(n2[k]), int(n3[k])] for k in range(1, 7) if n[k]}
                if E: D[str(kk)] = E
            if D: L[fk] = D
        if L: RB[str(c)] = L
    return RB


def write_lead_racer(races, out):
    """12/8: 先頭艇別連対率(選手の過去)。今日の各艇について、その選手が今日のコースに入った過去1年のレースで、
    1着が「どのコースの艇・どの決まり手」だったときに、自分が2着・3着に何回来たか。
    期間・条件: y1=直近1年 / n10=そのコースの直近10走 / loc=当地 / lady=女子戦 / G=SG〜G3 / ip=一般戦
    → lead_racer.json {"場_R": {艇: {条件: {決まり手(0=全て,1=逃げ,2=差し,3=まくり,4=まくり差し): {1着のコース: [回数, 2着, 3着]}}}}}"""
    cp = "live/lead_racer_cache.json"   # 同じ選手・同じコースなら前に作ったものを使う(毎回作ると10秒かかる)
    try: CA = json.load(open(cp))
    except Exception: CA = {}
    # 12/9: 進入を入れ直せるように、各選手の1〜6コースぶんを全部作る → {"場_R": {艇: {自分のコース: {条件: {決まり手: {1着のコース: [回数, 2着, 3着]}}}}}}
    sig = lambda r: "v2|" + "|".join(f"{b.get('tb')}" for b in r["boats"])
    if all(CA.get(f"{r['j']}_{r['r']}", {}).get("s") == sig(r) for r in races):
        json.dump({k: v["d"] for k, v in CA.items() if v.get("d")}, open(os.path.join(out, "lead_racer.json"), "w"), ensure_ascii=False, separators=(",", ":")); return
    try:
        H = pd.read_parquet("snap/racer_hist.parquet")
    except Exception:
        return
    G = {t: g.sort_values("di") for t, g in H.groupby("toban")}
    OUT = {}; MEMO = {}
    for r in races:
        key = f"{r['j']}_{r['r']}"
        if CA.get(key, {}).get("s") == sig(r):
            if CA[key].get("d"): OUT[key] = CA[key]["d"]
            continue
        R = {}
        for b in r["boats"]:
            if not b.get("tb"): continue
            mk = (int(b["tb"]), int(r["j"]))
            if mk not in MEMO: MEMO[mk] = racer_lead(G.get(mk[0]), mk[1])
            if MEMO[mk]: R[str(b["b"])] = MEMO[mk]
        if R: OUT[key] = R
        CA[key] = {"s": sig(r), "d": R}
    os.makedirs("live", exist_ok=True); json.dump(CA, open(cp, "w"), ensure_ascii=False, separators=(",", ":"))
    json.dump(OUT, open(os.path.join(out, "lead_racer.json"), "w"), ensure_ascii=False, separators=(",", ":"))


def write_racers(df, day, races, out):
    """選手ページ用 racers.json: その日の出走選手だけ。節間成績は 直近10走(前日まで) + 結果ページのデータ(day_*.json) + 今日の結果"""
    try:
        S = json.load(open("snap/racers.json")); MO = json.load(open("snap/motors.json"))
    except (OSError, ValueError):
        return
    asof = open("snap/asof.txt").read().strip() if os.path.exists("snap/asof.txt") else "0"
    site = os.environ.get("BOAT_SITE", "")
    extra = []   # (date, jcd, rno, boat->(toban), res)
    for k in range(1, 8):
        d = day - dt.timedelta(days=k); ymd = f"{d:%Y%m%d}"
        if ymd <= asof: break
        f = os.path.join(site, f"day_{d:%Y-%m-%d}.json") if site else ""
        if f and os.path.exists(f):
            for R in json.load(open(f)).get("races", []):
                extra.append((ymd, R))
    for R in races: extra.append((f"{day:%Y%m%d}", R))
    def from_race(ymd, R, tb):
        b = next((x["b"] for x in R["boats"] if x.get("tb") == tb), None)
        X = R.get("res")
        if b is None or not X: return None
        f = next((o["f"] for o in X["order"] if o["b"] == b), "-")
        crs = X.get("course") or []
        c = crs.index(str(b)) + 1 if str(b) in crs else None
        return [ymd, R["v"], R["r"], c, X["st"].get(str(b)), None, int(f) if str(f).isdigit() else f, "".join(str(o["b"]) for o in X["order"][:3])]
    O = {}
    for R in races:
        dy = re.search(r"(\d+)日目", R.get("ti") or "")
        start = (day - dt.timedelta(days=int(dy.group(1)) - 1)).strftime("%Y%m%d") if dy else f"{day:%Y%m%d}"
        for x in R["boats"]:
            tb = x.get("tb")
            if tb is None or str(tb) in O: continue
            st = S.get(str(tb), {})
            last = list(st.get("last", []))
            for ymd, RR in extra:
                v = from_race(ymd, RR, tb)
                if v and not any(l[0] == v[0] and l[2] == v[2] for l in last): last.append(v)
            last.sort(key=lambda l: (l[0], l[2]))
            sek = [l for l in last if l[0] >= start and l[1] == R["v"]]
            wk_all = st.get("wk", {})
            O.setdefault("_wk", {})
            mine = {str(b2["b"]): wk_all.get(str(b2["b"])) for RR in races for b2 in RR["boats"] if b2.get("tb") == tb}
            O[str(tb)] = dict(wk=mine, nm=x["nm"], cls=x["cls"], br=x["br"], age=x["age"], wt=x["wt"], m6=st.get("m6"), y1=st.get("y1"),
                              last=last[-10:], sek=sek, mo=MO.get(f"{R['j']}_{int(x['mno'])}") if x.get("mno") is not None else None)
    O.pop("_wk", None)
    json.dump(O, open(f"{out}/racers.json", "w"), ensure_ascii=False, separators=(",", ":"))

def deadlines_live(df, day, fetch):
    """公式サイトの締切予定時刻(番組表の時刻は当日ずれることがある。例: 12/6唐津は20分前後おそく変更)。
    場ごとに10分に1回、beforeinfo(1R)の「締切予定時刻」表を読む → {(jcd, rno): "HH:MM"}"""
    os.makedirs("live", exist_ok=True)
    path = f"live/dl_{day:%Y%m%d}.json"
    cache = json.load(open(path)) if os.path.exists(path) else {}
    if fetch:
        now = time.time(); ymd = f"{day:%Y%m%d}"
        def one(j):
            url = f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno=1&jcd={j:02d}&hd={ymd}"
            try:
                t = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36", "Accept-Language": "ja"}), timeout=20).read().decode("utf-8", "ignore")
            except Exception:
                return j, None
            i = t.find("締切予定時刻")
            if i < 0: return j, None
            return j, re.findall(r"<td[^>]*>(\d{1,2}:\d{2})</td>", t[i:i + 4000])[:12]
        todo = [int(j) for j in sorted(df["jcd_i"].unique()) if now - (cache.get(str(int(j))) or {}).get("ts", 0) > 600]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(6) as ex:
            for j, L in ex.map(one, todo):
                if L: cache[str(j)] = {"ts": now, "dl": [x.zfill(5) for x in L]}
                elif str(j) in cache: cache[str(j)]["ts"] = now - 300   # 失敗したら5分後にもう一度
        json.dump(cache, open(path, "w"))
    out = {}
    for j, v in cache.items():
        for i, x in enumerate(v.get("dl") or []): out[(int(j), i + 1)] = x
    return out

def lead_ai(df, KEY):
    """12/13: 先頭艇別。1着の艇 w を決めたとき、ほかの艇の2着率・3着率(scripts/lead_fit.py のモデル)。
    → {(jcd, rno): {w: {b: [2着率, 3着率]}}}。3着率は 2着の艇 s ごとの3着率を 2着率で重み付けして足す"""
    F = json.load(open("models/lead_feats.json")); m2 = lgb.Booster(model_file="models/lead2.txt"); m3 = lgb.Booster(model_file="models/lead3.txt")
    d = df.copy(); d["c"] = d["ex_course"].where(d["ex_course"].notna(), d["boat"]).astype(int)
    for c in set(F["F2"] + F["F3"]):
        if c not in d: d[c] = np.nan
    R2, R3 = [], []
    for key, g in d.groupby(KEY):
        if len(g) < 3: continue
        bs = list(g["boat"].astype(int)); cc = dict(zip(bs, g["c"]))
        for w in bs:
            o = g[g["boat"] != w].assign(_k=[key] * (len(g) - 1), _w=w, wc_=cc[w]); R2.append(o)
            for s_ in bs:
                if s_ == w: continue
                o3 = g[(g["boat"] != w) & (g["boat"] != s_)].assign(_k=[key] * (len(g) - 2), _w=w, _s=s_, wc_=cc[w], sc_=cc[s_]); R3.append(o3)
    A = pd.concat(R2, ignore_index=True); B = pd.concat(R3, ignore_index=True)
    for X in (A, B):
        X["dc"] = X["c"] - X["wc_"]; X["adc"] = X["dc"].abs(); X["inside"] = (X["c"] < X["wc_"]).astype(int)
    B["dc2"] = B["c"] - B["sc_"]
    A["s"] = m2.predict(A[F["F2"]]); B["s"] = m3.predict(B[F["F3"]])
    A["p"] = A["s"] / A.groupby(["_k", "_w"])["s"].transform("sum"); B["p"] = B["s"] / B.groupby(["_k", "_w", "_s"])["s"].transform("sum")
    P2 = {(k, w, int(b)): p for k, w, b, p in zip(A["_k"], A["_w"], A["boat"], A["p"])}
    B["q"] = B["p"] * [P2[(k, w, s_)] for k, w, s_ in zip(B["_k"], B["_w"], B["_s"])]
    P3 = B.groupby(["_k", "_w", "boat"])["q"].sum().to_dict()
    res = {}
    for (k, w, b), p in P2.items():
        res.setdefault(k, {}).setdefault(int(w), {})[b] = [round(float(p), 3), round(float(P3.get((k, w, b), 0)), 3)]
    return res


def predict(df, prefix, models, feats, base=None):
    for tg in ["win", "top2", "top3"]:
        m = models[tg]
        if base is None:
            df[f"{prefix}_{tg}"] = m.predict(df[feats])
        else:
            z = m.predict(df[feats], raw_score=True) + df[f"_b_{tg}"]
            df[f"{prefix}_{tg}"] = 1 / (1 + np.exp(-z))
    # 1着率はわずかに控えめに出るので、2025年で合わせた指数(1.03)で強弱をつけ直す(2026年で確認: 外れ具合 1.1771→1.1761)
    df[f"{prefix}_win"] = df[f"{prefix}_win"] ** 1.03
    s = {"win": 1, "top2": 2, "top3": 3}
    for tg, k in s.items():   # レース内で合計が 1/2/3 になるように
        df[f"{prefix}_{tg}"] = df[f"{prefix}_{tg}"] / df.groupby(KEY)[f"{prefix}_{tg}"].transform("sum") * k
    # 12/9: 場×コースの補正(scripts/calib_venue.py。2026年の前半で決めて後半で確認: 1号艇の1着率の平均が実際に合う、2〜6号艇も少し合う)
    try:
        CV = json.load(open("models/calib_venue.json")).get("win_" + prefix)
        if CV:
            c = (df["ex_course"].where(df["ex_course"].notna(), df["boat"]) if (prefix == "post" and "ex_course" in df) else df["boat"]).astype(int).clip(1, 6)
            a = [CV.get(str(int(j)), [0] * 6)[int(cc) - 1] for j, cc in zip(df["jcd_i"], c)]
            w = df[f"{prefix}_win"] * np.exp(np.array(a, dtype=float))
            df[f"{prefix}_win"] = w / w.groupby([df[k] for k in KEY]).transform("sum")
    except Exception as e:  # noqa: BLE001
        print("[WARN] 場の補正:", e)
    return df

def harville(p, n=10):
    """1着率から3連単の上位n点"""
    out = []
    b = list(p.keys())
    for a in b:
        for c in b:
            if c == a: continue
            for d in b:
                if d in (a, c): continue
                q = p[a] * p[c] / (1 - p[a]) * p[d] / (1 - p[a] - p[c])
                out.append((f"{a}-{c}-{d}", q))
    return sorted(out, key=lambda x: -x[1])[:n]

_T0 = [time.time()]
def tick(nm):
    t = time.time(); print(f"TIME {nm} {t - _T0[0]:.1f}s", flush=True); _T0[0] = t

def absent_map(day):
    """12/18: 欠場した艇。3連単のオッズ(live/odds_<日>.json、前の回に取ったもの)に、その艇が入る組が1つも無ければ欠場とみなす。
    {(場, R): {艇番, ...}}。欠場が分かったレースは、その艇を除いて(5艇などで)AIを予想し直す"""
    out = {}
    try:
        cache = json.load(open(f"live/odds_{day:%Y%m%d}.json"))
    except Exception:  # noqa: BLE001
        return out
    for k, od in cache.items():
        t3 = (od or {}).get("3t") or {}
        if len(t3) < 20: continue
        seen = set()
        for c, v in t3.items():
            if v: seen.update(int(x) for x in c.split("-"))
        ab = set(range(1, 7)) - seen
        if 1 <= len(ab) <= 2:
            j, r = map(int, k.split("_")); out[(j, r)] = ab
    return out

def post_ready(df, day):
    """12/19: 展示後AIに切り替えるレース。展示タイムだけでは出さず、オリ展(まわり足)も5艇以上そろってから。
    江戸川(3)はオリ展がないので展示タイムだけで出す。オリ展が来ないまま締切3分前になったら、展示タイムだけで出す"""
    tj = df.groupby(KEY)["tenji"].transform(lambda x: x.notna().sum() >= 5)
    ot = df.groupby(KEY)["ori_turn"].transform(lambda x: x.notna().sum() >= 5) if "ori_turn" in df else pd.Series(False, index=df.index)
    now = dt.datetime.now(JST)
    def late(dl):
        try: return now >= dt.datetime.combine(day, dt.time(*map(int, str(dl).split(":"))), JST) - dt.timedelta(minutes=3)
        except Exception: return True
    lt = df["deadline"].map(late) if (day == now.date() and "deadline" in df) else pd.Series(True, index=df.index)
    J = df["jcd_i"] if "jcd_i" in df else df["jcd"]
    return tj & (ot | (pd.Series(np.asarray(J, dtype=int), index=df.index) == 3) | lt)

def main():
    day = dt.date.fromisoformat(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else "site/boat"
    fetch = "--fetch" in sys.argv
    df = program(day)
    try: YS = yosen_live(day, df.copy())
    except Exception as e:  # noqa: BLE001
        print("[WARN] 予選突破:", e); YS = {}
    df["jcd_i"] = df["jcd"]
    DL = deadlines_live(df, day, fetch); tick("締切")   # 当日の正しい締切時刻で上書き
    if DL:
        df["deadline"] = [DL.get((int(j), int(r)), d) for j, r, d in zip(df["jcd"], df["rno"], df["deadline"])]
    # 12/18: 欠場した艇を除いてから、レースの中での順位・差などを作り、AIを予想する(欠場艇はサイトに「欠場」として残す)
    AB = absent_map(day)
    ab_mask = np.array([int(b) in AB.get((int(j), int(r)), ()) for j, r, b in zip(df["jcd"], df["rno"], df["boat"])], dtype=bool)
    DF_AB = df[ab_mask].copy(); df = df[~ab_mask].copy()
    if len(DF_AB): print("欠場:", sorted((int(j), int(r), int(b)) for j, r, b in zip(DF_AB["jcd"], DF_AB["rno"], DF_AB["boat"])))
    df = attach_snap(df)
    from features import add_grade
    HOLD0 = holding(day, fetch); tick("開催")
    add_grade(df, {j: v.get("gr") for j, v in HOLD0.items() if v.get("gr")})
    df["jcd"] = pd.Categorical(df["jcd_i"], categories=sorted(pd.read_csv("snap/jb.csv")["jcd"].unique()))
    M = lambda n: {tg: lgb.Booster(model_file=f"models/{n}_{tg}.txt") for tg in ["win", "top2", "top3"]}
    df = predict(df, "pre", M("pre"), PRE)
    df["jcd"] = df["jcd_i"]
    df, at = bc_live(df, day, fetch); tick("展示")
    df = post_features(df)
    pick = {int(k): v for k, v in json.load(open("models/sum_pick.json")).items()}
    df = sum_theory(df, pick)
    from slit import add_slit; df = add_slit(df)   # 12/7: sumの値が決まってからスリット(となりとの差)を作り直す(学習と同じ順)
    df["jcd"] = pd.Categorical(df["jcd_i"], categories=sorted(pd.read_csv("snap/jb.csv")["jcd"].unique()))
    # 12/10: F持ち(今期のフライング数)と、選手ごとの「本番のSTのくせ」(scripts/st_eval.py の snapshot)
    try:
        from flying import add_flying
        import parse_flying
        fl = pd.concat([pd.read_csv("snap/flying.csv"), parse_flying.recent(day)]).drop_duplicates(["date", "jcd", "rno", "boat"])
        df = add_flying(df.drop(columns=[c for c in ["f_now", "f_days", "f_now_c"] if c in df]), fl)
        rs = pd.read_csv("snap/racer_st.csv")
        df = df.drop(columns=[c for c in rs.columns if c != "toban" and c in df]).merge(rs, on="toban", how="left")
    except Exception as e:  # noqa: BLE001
        print("[WARN] F・STのくせ:", e)
        for c in ["f_now", "f_days", "rg_gap", "rg_gap_n", "rg_alert", "rg_alert_n"]:
            if c not in df: df[c] = np.nan
    # 12/11: 勝負駆け(今節の得点率。scripts/kakedashi.py)。前の日までの番組表と成績から(1日1回)
    try:
        import kakedashi, parse_flying
        cp = f"live/kd_{day:%Y%m%d}.csv"
        if os.path.exists(cp): KD = pd.read_csv(cp)
        else:
            parse_flying.recent(day)   # 直近の成績(K)をダウンロード
            kf = lambda d: (f"raw/K/{d:%Y}/k{d:%y%m%d}.lzh" if os.path.exists(f"raw/K/{d:%Y}/k{d:%y%m%d}.lzh") else None)
            KD = kakedashi.live(day, program(day), program, kf)
            y = day - dt.timedelta(days=1)
            if kf(y): KD.to_csv(cp, index=False)
        df = df.drop(columns=[c for c in KD.columns if c not in ("jcd", "toban") and c in df])
        KD["jcd"] = KD["jcd"].astype(int); df["_j"] = df["jcd"].astype(int)
        df = df.merge(KD.rename(columns={"jcd": "_j"}), on=["_j", "toban"], how="left").drop(columns="_j")
    except Exception as e:  # noqa: BLE001
        print("[WARN] 勝負駆け:", e)
    has = post_ready(df, day)
    d2 = df[has].copy()
    if len(d2):
        pm = M("post")
        for tg in ["win", "top2", "top3"]: d2[f"_b_{tg}"] = pm[tg].predict(d2[PRE + POST_T], raw_score=True)
        f2 = json.load(open("models/post2_feats.json"))
        if "sum_sens" in f2:   # 選手ごとの「sumの効きやすさ」(前日までのデータ)
            RC2 = ["sum_sens", "sum_sens2", "r_val", "r_val_n", "r_top_w"]
            try:
                rs = pd.read_csv("snap/racer_sum.csv"); rs = rs[["toban"] + [c for c in RC2 if c in rs.columns]]
                d2 = d2.drop(columns=[c for c in RC2 if c in d2]).merge(rs, on="toban", how="left")
            except OSError:
                pass
            for c in RC2:
                if c not in d2: d2[c] = np.nan
            d2["sum_sens_x"] = np.log(d2["sum_sens"].fillna(1.0)) * (-d2["sum_dev"])
            # 12/7: 前付けを除いて作った選手・場×コースの「sumの成績」
            d2["sum_sens2_x"] = np.log(d2["sum_sens2"].fillna(1.0)) * (-d2["sum_dev"])
            try:
                vs = pd.read_csv("snap/venue_sum.csv")
                d2["_vc"] = d2["jcd_i"].astype(int) * 10 + d2["ex_course"].where(d2["ex_course"].notna(), d2["boat"]).astype(int)
                d2 = d2.drop(columns=[c for c in ["v_sens", "v_top_w"] if c in d2]).merge(vs, on="_vc", how="left")
            except OSError:
                d2["v_sens"] = np.nan; d2["v_top_w"] = np.nan
            d2["v_sens_x"] = np.log(d2["v_sens"].fillna(1.0)) * (-d2["sum_dev"])
        # 12/10: ST予測AI(本番のSTの予測)と、スリアラが出たときに行かない選手
        try:
            d2["rg_alert_x"] = d2["rg_alert"] * d2["slit_tj"].fillna(0)
            SF = json.load(open("models/st_pred_feats.json"))
            for c in SF:
                if c not in d2: d2[c] = np.nan
            d2["st_pred"] = lgb.Booster(model_file="models/st_pred.txt").predict(d2[SF])
            g = d2.groupby(KEY)["st_pred"]; d2["st_pred_rk"] = g.rank(method="min"); d2["st_pred_dev"] = d2["st_pred"] - g.transform("mean")
            cc = d2["ex_course"].where(d2["ex_course"].notna(), d2["boat"])
            nb = d2[KEY].assign(_c=cc + 1, _sp=d2["st_pred"]).drop_duplicates(KEY + ["_c"])
            d2 = d2.assign(_c=cc).merge(nb, on=KEY + ["_c"], how="left"); d2["st_pred_in1"] = d2["st_pred"] - d2["_sp"]; d2 = d2.drop(columns=["_c", "_sp"])
        except Exception as e:  # noqa: BLE001
            print("[WARN] ST予測:", e)
        # 12/14: 選手ごとの決まり手(逃げ率・捲られ率・差され率・まくり率など。scripts/kimarite_rate.py)
        if "k_nige" in f2:
            try:
                from kimarite_rate import attach_live
                d2 = attach_live(d2)
            except Exception as e:  # noqa: BLE001
                print("[WARN] 決まり手:", e)
        for c in f2:
            if c not in d2: d2[c] = np.nan
        d2 = predict(d2, "post", M("post2"), f2, base=True)
        try:   # 12/10: sumの上乗せ分 = 今の展示後AI − 「6艇ともsumがレース平均だったら」の展示後AI
            d3 = d2.copy()
            for c in ["sum_dev", "sm_in1", "sm_in2", "sum_sens_x", "sum_sens2_x", "v_sens_x"]:
                if c in d3: d3[c] = 0.0
            if "sum_rk" in d3: d3["sum_rk"] = 3.5
            for tg in ["win", "top2", "top3"]: d3[f"_b_{tg}"] = pm[tg].predict(d3[PRE + POST_T], raw_score=True)
            d2["post_win_ns"] = predict(d3, "post", M("post2"), f2, base=True)["post_win"].values
        except Exception as e:  # noqa: BLE001
            print("[WARN] sumの上乗せ:", e); d2["post_win_ns"] = np.nan
        for c in ["sum_sens2", "r_top_w", "v_top_w"]:
            if c not in d2: d2[c] = np.nan
        if "st_pred" not in d2: d2["st_pred"] = np.nan
        df = df.merge(d2[KEY + ["boat", "post_win", "post_top2", "post_top3", "sum_sens2", "r_top_w", "v_top_w", "st_pred", "post_win_ns"]], on=KEY + ["boat"], how="left")
    else:
        for c in ["post_win", "post_top2", "post_top3", "st_pred", "post_win_ns"]: df[c] = np.nan
    # 12/7: 展開AI(どの艇がどの決まり手で1着か。scripts/kimarite_ai.py)。展示があれば展示後、なければ展示前のモデル
    try:
        KF = json.load(open("models/kim_feats.json")); KN = ["逃げ", "差し", "まくり", "まくり差し", "抜き"]
        for c in KF["post"]:
            if c not in df: df[c] = np.nan
        kz = np.zeros((len(df), 5))
        hp = post_ready(df, day).fillna(False).values.astype(bool)
        for nm, sel in (("pre", ~hp), ("post", hp)):
            if sel.sum():
                kz[sel] = lgb.Booster(model_file=f"models/kim_{nm}.txt").predict(df.loc[sel, KF[nm]])[:, 1:]
        kk = pd.DataFrame(kz, index=df.index, columns=KN)
        kk = kk.div(kk.sum(1).groupby([df[k] for k in KEY]).transform("sum"), axis=0)
        for c in KN: df["k_" + c] = kk[c].values
    except Exception as e:  # noqa: BLE001
        print("[WARN] 展開AI:", e)
        for c in ["逃げ", "差し", "まくり", "まくり差し", "抜き"]: df["k_" + c] = np.nan
    df["jcd"] = df["jcd_i"]
    try: LD = lead_ai(df, KEY)   # 12/13: 先頭艇別の専用モデル
    except Exception as e: print("[WARN] 先頭艇別:", e); LD = {}
    # 万舟率・3連単配当の中央値(展示前AIの1着率から。models/manshu_*)
    from manshu import race_feats, RF
    df["jcd"] = df["jcd_i"]; rf = race_feats(df.assign(p=df["pre_win"]), "p")
    cal = json.load(open("models/manshu_cal.json"))
    rf["man"] = np.interp(lgb.Booster(model_file="models/manshu_cls.txt").predict(rf[RF]), cal["x"], cal["y"])
    rf["q50"] = np.exp(lgb.Booster(model_file="models/manshu_q50.txt").predict(rf[RF]))
    MAN = {(int(r.jcd), int(r.rno)): (round(float(r.man), 3), int(round(r.q50, -1))) for r in rf.itertuples()}
    OD = odds_live(df, day, fetch); tick("オッズ")
    HOLD = holding(day, fetch); RES = results_live(df, day, fetch); tick("結果")
    races = []
    # 12/14: モーターの素質指数(選手の力・相性を抜いたモーターだけの強さ。3着内率の上乗せ)。snap/motor_pure.json
    try:
        MPU = json.load(open("snap/motor_pure.json"))["motor"]
    except Exception:
        MPU = {}
    def mq_of(jcd, mno):
        try:
            return (MPU.get(str(int(jcd))) or {}).get(str(int(mno)), [None, 0.0])[1]
        except Exception:
            return None
    for (jcd, rno), g in df.sort_values(["jcd", "rno", "boat"]).groupby(["jcd", "rno"]):
        r0 = g.iloc[0]
        boats = []
        for _, r in g.iterrows():
            f = lambda c, k=3: (None if pd.isna(r.get(c)) else round(float(r[c]), k))
            boats.append(dict(b=int(r["boat"]), nm=r["name"], cls=r["cls"], age=int(r["age"]), br=r["branch"], nw=f("nat_win", 2), lw=f("loc_win", 2),
                              n2=f("nat_2r", 1), l2=f("loc_2r", 1), wt=f("bweight", 1), mno=f("motor", 0), bno=f("boatno", 0), tb=int(r["toban"]), mq=(None if pd.isna(r.get("motor")) else mq_of(jcd, r["motor"])),
                              mo=f("motor_2r", 1), bo=f("boat_2r", 1), mi=f("mi_top3", 3), fi=f("fi_top3", 3), rbw=f("rb_win"), rbn=f("rb_n", 0), st=f("r_st_v", 2), wg=f("weight", 1), adj=f("adj", 1), ef=f("ex_f", 0),
                              pw=f("pre_win"), p2=f("pre_top2"), p3=f("pre_top3"), qw=f("post_win"), q2=f("post_top2"), q3=f("post_top3"),
                              tj=f("tenji", 2), es=f("ex_st", 2), ec=f("ex_course", 0), tl=f("tilt", 1), lap=f("ori_lap", 2), hf=f("ori_half", 2),
                              tn=f("ori_turn", 2), sr=f("ori_str", 2), sv=(None if pd.isna(r.get("sum_dev")) else round(-float(r["sum_dev"]), 2)), ss=f("sum_sens2", 2), rtw=f("r_top_w", 3), vtw=f("v_top_w", 3),
                              sd=(round(float(r["post_win"] - r["post_win_ns"]), 4) if r.get("post_win_ns") == r.get("post_win_ns") and r.get("post_win_ns") is not None and r.get("post_win") == r.get("post_win") else None),
                              kd=([round(float(r["kd_rate"]), 2), int(r["kd_rank"]), round(float(r["kd_gap"]), 2) if r.get("kd_gap") == r.get("kd_gap") else None] if r.get("kd_rate") == r.get("kd_rate") and r.get("kd_rate") is not None else None),
                              ys=(((YS.get(str(int(r["jcd"]))) or {}).get("r") or {}).get(str(int(r["toban"]))) if r.get("toban") == r.get("toban") else None),
                              fn=(int(r["f_now"]) if r.get("f_now") == r.get("f_now") and r.get("f_now") else None), sp=f("st_pred", 3),
                              ga=(f("rg_alert", 3) if (r.get("rg_alert_n") or 0) >= 5 else None), gn=(int(r["rg_alert_n"]) if (r.get("rg_alert_n") or 0) >= 5 else None), kp=(None if pd.isna(r.get("k_逃げ")) else [round(float(r["k_" + c]), 4) for c in ("逃げ", "差し", "まくり", "まくり差し", "抜き")])))
        # 12/18: 欠場艇はAIの数字を0にして残す(ページの並びを6艇のままにするため)
        for _, r in DF_AB[(DF_AB["jcd"].astype(int) == int(jcd)) & (DF_AB["rno"].astype(int) == int(rno))].iterrows():
            z0 = 0.0 if any(x.get("qw") is not None for x in boats) else None
            boats.append(dict(b=int(r["boat"]), nm=str(r["name"]) + "(欠場)", cls=r["cls"], age=int(r["age"]), br=r["branch"], tb=int(r["toban"]), ab=1,
                              pw=0.0, p2=0.0, p3=0.0, qw=z0, q2=z0, q3=z0))
        boats.sort(key=lambda x: x["b"])
        pw = {x["b"]: x["pw"] for x in boats}; qw = {x["b"]: x["qw"] for x in boats if x["qw"] is not None}
        _lk = tuple(r0[k] for k in KEY); _ld = LD.get(_lk) or {}
        races.append(dict(j=int(jcd), v=NAME[int(jcd)], r=int(rno), ld={str(w): {str(b): v for b, v in d.items()} for w, d in _ld.items()}, dl=r0.get("deadline"), cl=r0.get("race_class"), ti=r0.get("title"),
                          third=("まわり足" if pick.get(int(jcd)) == "turn" else "直線"), at=at.get(f"{jcd}_{rno}"),
                          man=MAN.get((int(jcd), int(rno)), (None, None))[0], q50=MAN.get((int(jcd), int(rno)), (None, None))[1],
                          od=OD.get(f"{int(jcd)}_{int(rno)}"), res=RES.get(f"{int(jcd)}_{int(rno)}"),
                          gr=(HOLD.get(int(jcd)) or {}).get("gr") or guess_grade(r0.get("title")), gn=int(r0.get("gr_n") or 0),
                          ct=(HOLD.get(int(jcd)) or {}).get("title") or "", dy=(HOLD.get(int(jcd)) or {}).get("day") or "",
                          boats=boats, tri_pre=[[k, round(v, 4)] for k, v in harville(pw)], tri_post=[[k, round(v, 4)] for k, v in harville(qw)] if len(qw) == 6 else []))
    os.makedirs(out, exist_ok=True)
    write_racers(df, day, races, out)
    try: write_lead_racer(races, out)
    except Exception as e: print("[WARN] 先頭艇別(選手):", e); tick("書き出し")
    try:   # 先頭艇別連対率(過去1年・場×ランク): 今日の場と全国だけ
        LA = json.load(open("snap/lead.json")); LEAD = {k: v for k, v in LA.items() if k == "0" or int(k) in {x["j"] for x in races}}
        LC = json.load(open("snap/lead_c.json")); LEADC = {k: v for k, v in LC.items() if k == "0" or int(k) in {x["j"] for x in races}}
    except Exception: LEAD = {}; LEADC = {}
    import hashlib
    tpl = open(os.path.join(os.path.dirname(__file__), "page.html"), encoding="utf-8").read()
    tv = hashlib.md5(tpl.encode()).hexdigest()[:8]
    try:   # 中身もページの作りも変わっていなければ書き換えない(サイトの更新を無駄に起こさない)
        old = json.load(open(f"{out}/data.json"))
        if old.get("tv") == tv and old["races"] == json.loads(json.dumps(races, ensure_ascii=False)):
            print(out, "変化なし"); return
    except (OSError, ValueError, KeyError):
        pass
    try: SLT = json.load(open("snap/slit_table.json"))   # 12/7: スリットアラート・展開シミュレーター用の過去の表
    except Exception: SLT = None
    data = dict(date=f"{day:%Y-%m-%d}", updated=dt.datetime.now(JST).strftime("%m/%d %H:%M"), tv=tv, races=races, lead=LEAD, leadc=LEADC, slit=SLT, ys={k: {kk: v[kk] for kk in ("d0", "k", "n")} | {"top": sorted(([int(t)] + x for t, x in v["r"].items()), key=lambda z: -z[1])} for k, v in YS.items()})
    try:   # 12/12: 新加速タイム風(scripts/kasoku_fit.py)。枠ごとの有利と重み
        data["ks"] = json.load(open("snap/kasoku.json"))
    except Exception as e: print("[WARN] 新加速:", e)
    try:   # 12/9: 進入を入れ直したときの補正(scripts/entry_fit.py)。今日の場の「コース別の率」と係数
        CRJ = json.load(open("snap/course_rate.json")); data["cr"] = {k: v for k, v in CRJ["rate"].items() if int(k) in {x["j"] for x in races}}; data["cra"] = CRJ["a"]
    except Exception as e: print("[WARN] 進入の補正:", e)
    json.dump(data, open(f"{out}/data.json", "w"), ensure_ascii=False)
    open(f"{out}/index.html", "w", encoding="utf-8").write(tpl.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)))
    print(out, len(races), "races; 展示後あり", sum(1 for r in races if r["tri_post"]))

if __name__ == "__main__":
    main()
