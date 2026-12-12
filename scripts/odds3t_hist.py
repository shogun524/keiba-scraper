"""過去レースの3連単の最終オッズ(boatrace.jp の odds3t ページ)を集める。GitHubの実行環境で動かす。
  python scripts/odds3t_hist.py <部分番号> <部分の数> <出力csv>
対象: data/result.csv の2026年のレースから、4日おきの日付(人気なのに負けそうな艇の確かめ用)"""
import csv
import sys
import time
import urllib.request

import pandas as pd
from bs4 import BeautifulSoup

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


def parse(html):
    soup = BeautifulSoup(html, "html.parser")
    t = next((t for t in soup.find_all("table") if t.find(class_="oddsPoint")), None)
    out = {}
    if t is None:
        return out
    second = [None] * 6
    for tr in t.find_all("tr"):
        c, third = 0, None
        for td in tr.find_all("td"):
            cls = td.get("class") or []
            if "oddsPoint" in cls:
                if second[c] and third:
                    try:
                        out[f"{c + 1}-{second[c]}-{third}"] = float(td.get_text(strip=True).replace(",", ""))
                    except ValueError:
                        pass
                c += 1; third = None
            elif td.get("rowspan"):
                second[c] = td.get_text(strip=True)
            else:
                x = td.get_text(strip=True)
                if x.isdigit() and len(x) == 1:
                    third = x
    return out


def main():
    part, n, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    r = pd.read_csv("data/result.csv", usecols=["date", "jcd", "rno"]).drop_duplicates()
    r = r[r.date >= 20260101]
    days = sorted(r.date.unique())[::4]
    r = r[r.date.isin(days)].sort_values(["date", "jcd", "rno"]).reset_index(drop=True)
    r = r.iloc[part::n]
    with open(outp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["date", "jcd", "rno", "combo", "odds"])
        for i, x in enumerate(r.itertuples()):
            url = f"https://www.boatrace.jp/owpc/pc/race/odds3t?rno={x.rno}&jcd={x.jcd:02d}&hd={x.date}"
            for k in range(3):
                try:
                    h = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30).read().decode("utf-8", "ignore"); break
                except Exception:  # noqa: BLE001
                    h = ""; time.sleep(3 + 3 * k)
            for c, o in parse(h).items():
                w.writerow([x.date, x.jcd, x.rno, c, o])
            if i % 200 == 0:
                print(i, len(r), flush=True)
            time.sleep(0.3)


if __name__ == "__main__":
    main()
