# 12/11: 5艇しか無いレースの番組表(B)の中身
pip install -q lhafile pandas > /dev/null 2>&1
cd ..
python - <<'PY' > probe/b_dump.txt 2>&1
import sys, urllib.request, io; sys.path.insert(0, "scripts")
from parse_mbrace import read, parse_b
import os
os.makedirs("/tmp/b", exist_ok=True); p = "/tmp/b/b261211.lzh"
open(p, "wb").write(urllib.request.urlopen(urllib.request.Request("https://www1.mbrace.or.jp/od2/B/202612/b261211.lzh", headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read())
t = read(p)
for jname in ["07BBGN", "20BBGN"]:
    i = t.find(jname); seg = t[i:i + 20000]
    for rn in ["２Ｒ", "６Ｒ"]:
        k = seg.find(" " + rn) if seg.find(" " + rn) >= 0 else seg.find(rn)
        print("=====", jname, rn); print(seg[k:k + 1500])
PY
