# 展示がいつ出るか: 公式(beforeinfo)とBOATCAST(tkz)を30秒ごとに比べる
end=$(( $(date +%s) + 1800 ))
while [ $(date +%s) -lt $end ]; do
  for jr in "07 09" "07 10" "15 10" "15 11" "24 09" "24 10"; do set -- $jr
    o=$(curl -s -m 15 -A "Mozilla/5.0" "https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno=$((10#$2))&jcd=$1&hd=$(TZ=Asia/Tokyo date +%Y%m%d)" | grep -oE 'is-fs12">\s*[0-9]\.[0-9]{2}\s*<' | head -1 | grep -oE '[0-9]\.[0-9]{2}')
    b=$(curl -s -m 15 "https://race.boatcast.jp/hp_txt/$1/bc_j_tkz_$(TZ=Asia/Tokyo date +%Y%m%d)_$1_$2.txt" | head -c 300 | tr -d '\r\n' | cut -c1-60)
    echo "$(TZ=Asia/Tokyo date +%H:%M:%S) $1-$2 公式[$o] BC[$b]" >> times.txt
  done; sleep 30
done
