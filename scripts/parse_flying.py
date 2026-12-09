"""12/10: raw/K(成績)から、フライング(F)・出遅れ(L)の記録だけを拾う → data/flying.csv
(parse_mbrace の成績の読み取りは着順が数字の行だけなので、F・L の行が入っていない)
列: date, jcd, rno, boat, toban, kind(F/L), st"""
import os, re, sys, glob
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from parse_mbrace import read, RH

RX = re.compile(r"^\s+(F|L\d?)\s+(\d)\s+(\d{4})\s.*?\s(F|L)?(\d?\.\d\d)\s")

def parse_file(p):
    ymd = int("20" + re.search(r"k(\d{6})", p).group(1)); out = []
    try: t = read(p)
    except Exception: return out
    jcd = rno = None
    if True:
        for l in t.split("\n"):
            m = re.match(r"^(\d\d)KBGN", l)
            if m: jcd = int(m.group(1)); rno = None; continue
            if re.match(r"^\d\dKEND", l): jcd = None; continue
            if jcd is None: continue
            h = RH.match(l)
            if h: rno = int(h.group(1)); continue
            m = RX.match(l)
            if m and rno: out.append(dict(date=ymd, jcd=jcd, rno=rno, boat=int(m.group(2)), toban=int(m.group(3)), kind=m.group(1)[0], st=float(m.group(5))))
    return out


def recent(day, days=40):
    """本番用: 前日から days 日前までの成績(K)をダウンロードして F を拾う(1日1回だけ。live/flying_日付.csv に残す)"""
    import datetime as dt, urllib.request
    cp = f"live/flying_{day:%Y%m%d}.csv"
    if os.path.exists(cp): return pd.read_csv(cp)
    out = []
    for i in range(1, days + 1):
        d = day - dt.timedelta(days=i); p = f"raw/K/{d:%Y}/k{d:%y%m%d}.lzh"
        if not os.path.exists(p):
            try:
                b = urllib.request.urlopen(urllib.request.Request(f"https://www1.mbrace.or.jp/od2/K/{d:%Y%m}/k{d:%y%m%d}.lzh", headers={"User-Agent": "Mozilla/5.0"}), timeout=20).read()
                if len(b) < 100 or b[:2] == b"<!": continue
                os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(b)
            except Exception: continue
        out += parse_file(p)
    r = pd.DataFrame(out, columns=["date", "jcd", "rno", "boat", "toban", "kind", "st"])
    y = day - dt.timedelta(days=1)
    if os.path.exists(f"raw/K/{y:%Y}/k{y:%y%m%d}.lzh"):   # 前日の成績が出てからは1日1回だけ
        os.makedirs("live", exist_ok=True); r.to_csv(cp, index=False)
    return r


def main():
    out = []
    for p in sorted(glob.glob("raw/K/**/*.lzh", recursive=True)):
        out += parse_file(p)
    d = pd.DataFrame(out).drop_duplicates(); d.to_csv("data/flying.csv", index=False); print(len(d), d.kind.value_counts().to_dict(), d.date.min(), d.date.max())

if __name__ == "__main__":
    main()
