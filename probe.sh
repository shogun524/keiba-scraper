UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
H=https://race.boatcast.jp
date -u > when.txt
for jr in "23 08" "22 04" "03 04"; do set -- $jr
  curl -sSL -m 20 -A "$UA" -o "tkz_$1_$2.txt" "$H/hp_txt/$1/bc_j_tkz_20261206_$1_$2.txt"
  curl -sSL -m 20 -A "$UA" -o "ori_$1_$2.txt" "$H/txt/$1/bc_oriten_20261206_$1_$2.txt"; done
