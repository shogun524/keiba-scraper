"""raw/B, raw/K の LZH → data/program.csv(番組表), data/result.csv(成績), data/payout.csv(払戻)"""
import os, re, sys, glob, unicodedata
import pandas as pd, lhafile

Z = str.maketrans("０１２３４５６７８９", "0123456789")
def nk(s): return unicodedata.normalize("NFKC", s)

def read(p):
    lf = lhafile.Lhafile(p)
    return "".join(lf.read(n).decode("cp932", "replace") for n in lf.namelist())

RB = re.compile(r"^([1-6]) (\d{4})(.{4})(\d{2})(.{2})(\d{2})([AB][12]) *(\d{1,2}\.\d\d) *(100\.00|\d{1,2}\.\d\d) *(\d{1,2}\.\d\d) *(100\.00|\d{1,2}\.\d\d) *(\d{1,3}?) *(100\.00|\d{1,2}\.\d\d) *(\d{1,3}?) *(100\.00|\d{1,2}\.\d\d)")   # 12/11: 2率が100.00だとNOとくっつく(例 8100.00)
def parse_b(txt, ymd):
    rows = []; jcd = None; rno = None; meta = {}
    for l in txt.split("\n"):
        m = re.match(r"^(\d\d)BBGN", l)
        if m: jcd = int(m.group(1)); title = None; continue
        if jcd is not None and title is not None and not title.startswith("@") and l.startswith("          ") and l.strip() and "＊" not in l and "－" not in l and "第" not in l.strip()[:1]:
            title = "@" + nk(l).strip() + " " + title.split(" ")[-1] if " " in title else "@" + nk(l).strip(); continue   # 全角で長い正式名(先頭行は途中で切れる)
        if jcd is not None and title is None and l.startswith("ボートレース"):
            mt = re.search(r"\d+月\s*\d+日\s+(.*?)\s+第\s*(\d+)日", nk(l))
            title = f"{mt.group(1).strip()} {mt.group(2)}日目" if mt else ""; continue
        if re.match(r"^\d\dBEND", l): jcd = None; continue
        if jcd is None: continue
        h = re.match(r"^[ 　]*([０-９]+)Ｒ\s+(\S+).*?Ｈ([０-９]+)ｍ", l)
        if h:
            rno = int(h.group(1).translate(Z)); meta = dict(race_class=nk(h.group(2)), dist=int(h.group(3).translate(Z)))
            dl = re.search(r"締切予定([０-９]+)：([０-９]+)", l)
            if dl: meta["deadline"] = f"{int(dl.group(1).translate(Z)):02d}:{dl.group(2).translate(Z)}"
            if "進入固定" in l: meta["fixed"] = 1
            continue
        m = RB.match(l)
        if m and rno:
            g = m.groups()
            rows.append(dict(date=ymd, jcd=jcd, rno=rno, boat=int(g[0]), toban=int(g[1]), name=nk(g[2]).replace(" ", ""), age=int(g[3]),
                             title=(title or "").lstrip("@"), branch=nk(g[4]), bweight=int(g[5]), cls=g[6], nat_win=float(g[7]), nat_2r=float(g[8]), loc_win=float(g[9]),
                             loc_2r=float(g[10]), motor=int(g[11]), motor_2r=float(g[12]), boatno=int(g[13]), boat_2r=float(g[14]), **meta))
    return rows

RH = re.compile(r"^\s+(\d+)R\s+(\S+)\s.*?H(\d+)m\s+(\S+)\s+風\s+(\S+)\s+(\d+)m\s+波\s+(\d+)cm")
RR = re.compile(r"^\s+(\S\S)\s+([1-6]) (\d{4}) (.{8,9}?)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(\d)\s+(F?L?[\d.]+|K\.?|L\.?)\s*(\S*)")
PAY = {"単勝": "tan", "複勝": "fuku", "２連単": "nt", "２連複": "nf", "拡連複": "wide", "３連単": "st", "３連複": "sf"}
def parse_k(txt, ymd):
    res, pay = [], []; jcd = None; rno = None; meta = {}; bet = None
    for l in txt.split("\n"):
        m = re.match(r"^(\d\d)KBGN", l)
        if m: jcd = int(m.group(1)); continue
        if re.match(r"^\d\dKEND", l): jcd = None; continue
        if jcd is None: continue
        h = RH.match(l)
        if h:
            rno = int(h.group(1)); meta = dict(weather=h.group(4), wind_dir=h.group(5), wind=int(h.group(6)), wave=int(h.group(7))); bet = None; continue
        if rno and "ﾚｰｽﾀｲﾑ" in l:
            km = l.split("ﾚｰｽﾀｲﾑ")[-1].strip().replace("\u3000", "")
            meta["kimarite"] = km or None; continue
        m = RR.match(l)
        if m and rno:
            g = m.groups(); fin = g[0]
            res.append(dict(date=ymd, jcd=jcd, rno=rno, boat=int(g[1]), toban=int(g[2]), finish=int(fin) if fin.isdigit() else None, fin_raw=fin,
                            tenji_k=float(g[6]) if g[6] not in (".", "") else None, course=int(g[7]),
                            st=float(g[8].lstrip("FL")) if re.match(r"^F?L?[\d.]*\d", g[8]) else None, st_f=1 if g[8].startswith("F") else 0, **meta))
            continue
        if rno:
            s = l.strip()
            for k, v in PAY.items():
                if s.startswith(k): bet = v; s = s[len(k):].strip(); break
            else:
                if not re.match(r"^[\d-]+\s+\d+", s): 
                    if not s: bet = None
                    continue
            if bet:
                for combo, yen, pop in re.findall(r"([\d-]+)\s+(\d+)(?:\s+人気\s+(\d+))?", s):
                    pay.append(dict(date=ymd, jcd=jcd, rno=rno, bet=bet, combo=combo, yen=int(yen), pop=int(pop) if pop else None))
    return res, pay

def main(src="raw", dst="data"):
    os.makedirs(dst, exist_ok=True)
    P, R, Y = [], [], []
    for p in sorted(glob.glob(os.path.join(src, "B", "*", "*.lzh"))):
        try: P += parse_b(read(p), "20" + os.path.basename(p)[1:7])
        except Exception as e: print("B", p, e)
    for p in sorted(glob.glob(os.path.join(src, "K", "*", "*.lzh"))):
        try:
            r, y = parse_k(read(p), "20" + os.path.basename(p)[1:7]); R += r; Y += y
        except Exception as e: print("K", p, e)
    for n, d in (("program", P), ("result", R), ("payout", Y)):
        pd.DataFrame(d).to_csv(os.path.join(dst, n + ".csv"), index=False); print(n, len(d))

if __name__ == "__main__":
    main(*sys.argv[1:])
