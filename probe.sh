# 展示がいつ出るか: 公式(beforeinfo)とBOATCAST(tkz)を20秒ごとに比べる(初めて展示タイムが入った時刻)
cat > p.py <<'P'
import sys, time, re, urllib.request, datetime as dt
sys.path.insert(0, "../scripts"); from parse_bc import parse_tkz
JST = dt.timezone(dt.timedelta(hours=9)); ymd = dt.datetime.now(JST).strftime("%Y%m%d")
R = [(24, 11), (7, 11), (15, 12), (24, 12)]; seen = {}
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36", "Accept-Language": "ja"}
def get(u):
    try: return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=15).read().decode("utf-8", "ignore")
    except Exception as e: return "ERR " + str(e)
end = time.time() + 3000
while time.time() < end:
    for j, r in R:
        o = get(f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={r}&jcd={j:02d}&hd={ymd}")
        ot = re.findall(r'<td rowspan="4">\s*(\d\.\d\d)\s*</td>', o)
        b = get(f"https://race.boatcast.jp/hp_txt/{j:02d}/bc_j_tkz_{ymd}_{j:02d}_{r:02d}.txt")
        T = parse_tkz(b) if not b.startswith("ERR") else {}
        bt = [v.get("tenji") for v in T.values() if v.get("tenji")]
        now = dt.datetime.now(JST).strftime("%H:%M:%S")
        for src, ok in (("公式", bool(ot)), ("BC", bool(bt))):
            if ok and (j, r, src) not in seen: seen[(j, r, src)] = now; print(now, j, r, src, ot[:6] if src == "公式" else bt, flush=True)
        if (j, r, "x") not in seen: seen[(j, r, "x")] = 1; print(now, j, r, "official len", len(o), "Denied" in o, o[:80].replace("\n"," "), flush=True)
    time.sleep(20)
P
pip install -q pandas >/dev/null 2>&1; python3 p.py > times2.txt 2>&1
