# 江戸川の展示: 公式とBOATCASTのどちらが先か(20秒ごと、30分)
pip install -q pandas lightgbm numpy lhafile scikit-learn >/dev/null 2>&1
cat > p.py <<'P'
import sys, time, re, urllib.request, datetime as dt
sys.path.insert(0, "../scripts"); from parse_bc import parse_tkz
import predict_day as PD
JST = dt.timezone(dt.timedelta(hours=9)); ymd = dt.datetime.now(JST).strftime("%Y%m%d"); seen = {}
end = time.time() + 1800
while time.time() < end:
    for j, r in ((3, 4), (3, 5)):
        o = PD.get_official(j, r, ymd); T2 = PD.parse_official(o)
        b = PD.get(f"https://race.boatcast.jp/hp_txt/{j:02d}/bc_j_tkz_{ymd}_{j:02d}_{r:02d}.txt"); T = parse_tkz(b) if b else {}
        now = dt.datetime.now(JST).strftime("%H:%M:%S")
        n1 = sum(1 for v in T2.values() if v.get("tenji")); n2 = sum(1 for v in T.values() if v.get("tenji"))
        raw = re.findall(r'<td rowspan="4">\s*(\d\.\d\d)\s*</td>', o)
        for src, n in (("公式", n1), ("BC", n2), ("公式raw", len(raw))):
            if n and (r, src) not in seen: seen[(r, src)] = now; print(now, r, src, n, flush=True)
        if (r, "len") not in seen: seen[(r, "len")] = 1; print(now, r, "official len", len(o), flush=True)
    time.sleep(20)
P
PYTHONPATH=../scripts python3 p.py > times3.txt 2>&1
