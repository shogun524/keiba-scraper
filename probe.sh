UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
g(){ curl -sSL -m 30 -A "$UA" -o "$1" -w "$1 %{http_code} %{size_download}\n" "$2"; }
for f in OriginalDisplayData StartDisplay PastRaces; do g "js_$f.js" "https://race.boatcast.jp/assets/js/$f.js"; done
grep -ohE '.{120}(bc_|txt/).{160}' js_OriginalDisplayData.js > ori_hits.txt
P=$(grep -oE 'bc_[a-z0-9_]+' js_OriginalDisplayData.js | sort -u | head -3); echo "$P" > ori_patterns.txt
for p in $P; do
  g "now_${p}02_12.txt" "https://race.boatcast.jp/hp_txt/02/${p}20261205_02_12.txt"
  g "old_${p}02_12.txt" "https://race.boatcast.jp/txt/replay/2026/02/${p}20261205_02_12.txt"
  g "old2_${p}02_12.txt" "https://race.boatcast.jp/hp_txt/02/${p}20250105_02_12.txt"
  g "old3_${p}.txt" "https://race.boatcast.jp/txt/replay/2025/02/${p}20250105_02_12.txt"
done
