UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
H=https://race.boatcast.jp
date -u > when.txt
for jr in "23 09" "02 05" "10 09" "22 05" "03 05"; do set -- $jr
  for f in hp_txt/$1/bc_j_tkz m_txt/$1/bc_j_tkz txt/$1/bc_j_tkz hp_txt/$1/bc_j_str3 txt/$1/bc_oriten txt/$1/bc_j_tenji hp_txt/$1/bc_tenji; do
    curl -sSL -m 20 -A "$UA" -o "$(echo $f | tr / _)_$1_$2.txt" -w "$f $1 $2 %{http_code} %{size_download}\n" "$H/${f}_20261206_$1_$2.txt" >> sizes.txt; done; done
curl -sSL -m 20 -A "$UA" -o js_main.js "$H/assets/js/main.js"; grep -oE 'bc_[a-z0-9_]+' js_main.js | sort -u > bc_names.txt
