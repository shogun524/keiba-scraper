"""BOATCAST(公式)の直前情報とオリジナル展示を取る。
  直前情報 bc_j_tkz : 展示タイム・体重・チルト・調整重量・スタート展示 など
  オリ展   bc_oriten: 一周・まわり足・直線(場によって半周など。江戸川は計測なし)
過去分は2025年1月ごろから残っている。1場1日を1ファイル(raw/bc/YYYY/YYYYMMDD_場.txt)にまとめる。
使い方: python scripts/fetch_boatcast.py 2025-01-01 2025-01-31
"""
import os, sys, time, datetime as dt, urllib.request

H = "https://race.boatcast.jp"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}

def get(url):
    for t in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
                b = r.read().decode("utf-8", "replace")
            return b if b.startswith("data=") else ""   # 無いときはトップページ(HTML)が返る
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return ""
            time.sleep(2)
        except Exception:
            time.sleep(2)
    return ""

def day(d, out, venues=range(1, 25)):
    ymd = d.strftime("%Y%m%d"); n = 0
    for j in venues:
        jcd = f"{j:02d}"
        path = os.path.join(out, d.strftime("%Y"), f"{ymd}_{jcd}.txt")
        if os.path.exists(path):
            continue
        first = get(f"{H}/hp_txt/{jcd}/bc_j_tkz_{ymd}_{jcd}_01.txt"); time.sleep(0.05)
        if not first:
            continue   # この日この場は開催なし
        parts = []
        for r in range(1, 13):
            tkz = first if r == 1 else get(f"{H}/hp_txt/{jcd}/bc_j_tkz_{ymd}_{jcd}_{r:02d}.txt")
            ori = get(f"{H}/txt/{jcd}/bc_oriten_{ymd}_{jcd}_{r:02d}.txt")
            time.sleep(0.05)
            if not tkz and not ori:
                continue
            parts.append(f"### R{r} tkz\n{tkz}\n### R{r} oriten\n{ori}\n")
        if parts:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w", encoding="utf-8").write("".join(parts)); n += 1
    return n

def main():
    a = dt.date.fromisoformat(sys.argv[1]); b = dt.date.fromisoformat(sys.argv[2])
    out = sys.argv[3] if len(sys.argv) > 3 else "raw/bc"
    g = int(sys.argv[4]) if len(sys.argv) > 4 else 0   # 0=全場 / 1,2,3 = 1-8場,9-16場,17-24場
    ven = range(1, 25) if g == 0 else range(g*8-7, g*8+1)
    d = a; tot = 0
    while d <= b:
        k = day(d, out, ven); tot += k
        print(d, k, flush=True)
        d += dt.timedelta(days=1)
    print("done", tot)

if __name__ == "__main__":
    main()
