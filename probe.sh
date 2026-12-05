UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
g(){ curl -sSL -m 30 -A "$UA" -o "$1" -w "$1 %{http_code} %{size_download}\n" "$2"; }
H=https://race.boatcast.jp
g hold.json "$H/api_txt/getHoldingList2_20261205.json"
g hold6.json "$H/api_txt/getHoldingList2_20261206.json"
g end.json "$H/api_txt/getEndRaceList2_20261205_19.json"
g end2.json "$H/api_txt/getEndRaceList2_19_20261205.json"
for p in "txt/19/bc_rs1_20261205_19_09" "txt/19/bc_rs2_20261205_19_09" "m_txt/19/bc_rs1_20261205_19_09" "m_txt/19/bc_rs2_20261205_19_09" "txt/replay/2026/19/bc_rs1_20261205_19_09" "hp_txt/19/bc_rs1_20261205_19_09" "m_txt/19/bc_rc1_20261205_19" "txt/19/bc_kakutei_od3_20261205_19_09"; do g "$(echo $p | tr / _).txt" "$H/$p.txt"; done
for f in TodayRaceResultList RacePerformance main; do g "js_$f.js" "$H/assets/js/$f.js"; done
grep -ohE '.{80}(api_txt|bc_rs|bc_rc|getEnd|getHolding)[^"`]{0,100}.{60}' js_*.js | sort -u > hits.txt
