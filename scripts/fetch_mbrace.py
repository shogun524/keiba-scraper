"""ボートレース公式(mbrace)のダウンロードデータを取る。
B=番組表(出走表), K=競走成績。1日1ファイルのLZH(中身はShift_JISの固定長テキスト)。
使い方: python scripts/fetch_mbrace.py 2022-01-01 2026-12-05
"""
import os, sys, time, datetime as dt, urllib.request

BASE = "https://www1.mbrace.or.jp/od2/{kind}/{ym}/{k}{ymd}.lzh"

def fetch(kind, d, out):
    path = os.path.join(out, kind, d.strftime("%Y"), f"{kind.lower()}{d:%y%m%d}.lzh")
    if os.path.exists(path):
        return "skip"
    url = BASE.format(kind=kind, ym=d.strftime("%Y%m"), k=kind.lower(), ymd=d.strftime("%y%m%d"))
    for t in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                b = r.read()
            if len(b) < 100 or b[:2] == b"<!" or b"<html" in b[:200].lower():
                return "none"
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "wb").write(b)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "none"
            time.sleep(3)
        except Exception:
            time.sleep(3)
    return "err"

def main():
    a = dt.date.fromisoformat(sys.argv[1]); b = dt.date.fromisoformat(sys.argv[2])
    out = sys.argv[3] if len(sys.argv) > 3 else "raw"
    cnt = {}
    d = a
    while d <= b:
        for kind in ("B", "K"):
            r = fetch(kind, d, out); cnt[r] = cnt.get(r, 0) + 1
            if r != "skip":
                time.sleep(0.2)
        if d.day == 1:
            print(d, cnt, flush=True)
        d += dt.timedelta(days=1)
    print("done", cnt)

if __name__ == "__main__":
    main()
