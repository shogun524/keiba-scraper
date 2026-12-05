UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
g(){ curl -sSL -m 30 -A "$UA" -o "$1" -w "$1 %{http_code} %{size_download}\n" "$2"; }
for d in 20261205 20261101 20250105 20240105 20230105 20220105; do
  g "ori_02_$d.txt" "https://race.boatcast.jp/txt/02/bc_oriten_${d}_02_12.txt"
  g "tkz_02_$d.txt" "https://race.boatcast.jp/hp_txt/02/bc_j_tkz_${d}_02_12.txt"
done
for j in 01 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24; do g "ori_${j}_20261205.txt" "https://race.boatcast.jp/txt/${j}/bc_oriten_20261205_${j}_01.txt"; done
