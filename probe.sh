UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
g(){ curl -sSL -m 30 -A "$UA" -o "$1" -w "$1 %{http_code} %{size_download}\n" "$2"; }
H=https://race.boatcast.jp
for k in smt_od3 kakutei_od3 smt_od2 kakutei_od2 smt_od1 kakutei_od1 rs1 rs2; do g "$k.txt" "$H/txt/19/bc_${k}_20261205_19_12.txt"; done
g rs1_m.txt "$H/m_txt/19/bc_rs1_20261205_19_09.txt"
