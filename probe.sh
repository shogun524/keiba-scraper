# 12/13: 過去レースの3連単オッズ(boatrace.jp)が取れるか
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
for u in "rno=1&jcd=01&hd=20261101" "rno=12&jcd=12&hd=20260601" "rno=5&jcd=24&hd=20250105"; do
  n=$(echo $u | tr '&=' '__'); code=$(curl -sL -A "$UA" -o odds3t_$n.html -w "%{http_code} %{size_download}" "https://www.boatrace.jp/owpc/pc/race/odds3t?$u"); echo "$n $code" >> odds_status.txt
done
