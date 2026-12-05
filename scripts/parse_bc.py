"""raw/bc/YYYY/YYYYMMDD_場.txt(BOATCASTの直前情報・オリ展)→ data/bc.csv
1行=1艇: date,jcd,rno,boat, tenji(展示タイム), adj(調整重量kg), weight(体重), tilt, ex_course(スタ展の進入コース), ex_st(スタ展ST), ex_f(スタ展F),
          ori_lap(一周), ori_half(半周), ori_turn(まわり足), ori_str(直線)
"""
import os, re, sys, glob
import pandas as pd

ORI = {"一周": "ori_lap", "半周": "ori_half", "まわり足": "ori_turn", "回り足": "ori_turn", "直線": "ori_str"}

def num(x):
    x = (x or "").replace(" ", "")
    try: return float(x)
    except ValueError: return None

def parse_tkz(txt):
    L = [l for l in txt.split("\n")[1:] if l.strip()]
    if len(L) < 7: return {}
    out = {}
    for i, l in enumerate(L[1:7]):
        c = l.split("\t")
        if len(c) < 7: continue
        out[i + 1] = dict(tenji=num(c[1]), adj=(num(c[3]) or 0) / 10, weight=num(c[4]), tilt=num(c[6]))
    if len(L) >= 8:
        c = L[7].split("\t")
        for k in range(6):
            seg = c[k*3:k*3+3]
            if len(seg) < 2 or not seg[0].strip().isdigit(): continue
            b = int(seg[0]); st = seg[1].strip()
            if b in out:
                out[b].update(ex_course=k + 1, ex_st=num(st.replace("L", "")) if st and st[0] in ".0123456789" else None,
                              ex_f=1 if len(seg) > 2 and seg[2].strip() in ("F", "L") else 0)
    return out

def parse_ori(txt):
    L = [l for l in txt.split("\n")[1:] if l.strip()]
    if len(L) < 3: return {}
    head = [re.sub(r"\s|　", "", h) for h in L[1].split("\t")]
    cols = [next((v for k, v in ORI.items() if k in h), None) for h in head]   # 「半周ラップ」なども拾う
    out = {}
    for l in L[2:8]:
        c = l.split("\t")
        if not c[0].strip().isdigit(): continue
        out[int(c[0])] = {k: num(v) for k, v in zip(cols, c[2:]) if k}
    return out

def main(src="raw/bc", dst="data/bc.csv"):
    rows = []
    for p in sorted(glob.glob(os.path.join(src, "*", "*.txt"))):
        ymd, jcd = os.path.basename(p)[:-4].split("_")
        txt = open(p, encoding="utf-8").read()
        for blk in re.split(r"^### ", txt, flags=re.M)[1:]:
            hd, _, body = blk.partition("\n")
            m = re.match(r"R(\d+) (tkz|oriten)", hd)
            if not m: continue
            r, kind = int(m.group(1)), m.group(2)
            d = parse_tkz(body) if kind == "tkz" else parse_ori(body)
            for b, v in d.items():
                rows.append(dict(date=ymd, jcd=int(jcd), rno=r, boat=b, **v))
    df = pd.DataFrame(rows)
    if df.empty: print("no rows"); return
    df = df.groupby(["date", "jcd", "rno", "boat"], as_index=False).first()
    os.makedirs(os.path.dirname(dst), exist_ok=True); df.to_csv(dst, index=False)
    print(dst, len(df), df.columns.tolist())

if __name__ == "__main__":
    main(*sys.argv[1:])
