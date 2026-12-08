"""公式(boatrace.jp)の直前情報を、常駐の横でずっと取り続ける(12/8)。
公式のページは返ってくるのに10秒ほどかかるので、予測の1回ごとに待つと更新が遅くなる。別に取って live/off_YYYYMMDD.json に置き、
predict_day.py はそれを読むだけにする。対象は締切の35分前〜締切のレースで、まだ全艇の展示タイムが取れていないもの。
使い方: python scripts/official_poller.py <サイトのdata.jsonのパス>
"""
import sys, os, json, time, datetime as dt
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
import predict_day as PD

JST = dt.timezone(dt.timedelta(hours=9))
SITE = sys.argv[1] if len(sys.argv) > 1 else "site_repo/docs/boat/data.json"
os.makedirs("live", exist_ok=True)
while True:
    try:
        d = json.load(open(SITE)); day = d["date"]; ymd = day.replace("-", "")
        path = f"live/off_{ymd}.json"
        cache = json.load(open(path)) if os.path.exists(path) else {}
        now = dt.datetime.now(JST); todo = []
        for r in d["races"]:
            if not r.get("dl"): continue
            t = dt.datetime.strptime(f"{day} {r['dl']}", "%Y-%m-%d %H:%M").replace(tzinfo=JST)
            k = f"{r['j']}_{r['r']}"; nb = len(r.get("boats") or []) or 6
            if t - dt.timedelta(minutes=35) <= now <= t and (cache.get(k) or {}).get("n", 0) < nb:
                todo.append((int(r["j"]), int(r["r"]), k))
        def one(x):
            try:
                req = PD.urllib.request.Request(f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={x[1]}&jcd={x[0]:02d}&hd={ymd}",
                                                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36", "Accept-Language": "ja"})
                html = PD.urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
            except Exception:
                return x[2], {}
            return x[2], PD.parse_official(html)
        with ThreadPoolExecutor(8) as ex:
            for k, T in ex.map(one, todo):
                n = sum(1 for v in T.values() if v.get("tenji"))
                if n > (cache.get(k) or {}).get("n", 0):
                    cache[k] = {"tkz": {str(b): v for b, v in T.items()}, "n": n, "at": dt.datetime.now(JST).strftime("%H:%M:%S")}
        json.dump(cache, open(path + ".tmp", "w"), ensure_ascii=False); os.replace(path + ".tmp", path)
    except Exception as e:  # noqa: BLE001
        print("[official_poller]", e, flush=True)
    time.sleep(8)
