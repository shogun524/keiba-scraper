UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
g(){ curl -sSL -m 30 -A "$UA" -o "$1" -w "$1 %{http_code} %{size_download}\n" "$2"; }
for f in OddsThreeWayBet OddsTwoWayBet OddsOtherBet TodayRaceResultList RacePerformance; do g "js_$f.js" "https://race.boatcast.jp/assets/js/$f.js"; done
grep -ohE '.{60}(bc_|txt/)[^"`]{0,80}.{40}' js_*.js | sort -u > hits.txt
g before.html "https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno=9&jcd=19&hd=20261205"
