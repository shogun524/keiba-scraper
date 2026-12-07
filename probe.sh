# 終わったレースのオッズのファイルが残っているか
D=$(TZ=Asia/Tokyo date +%Y%m%d)
for jr in "24 01" "24 05" "15 03" "07 10"; do set -- $jr
  for k in od3 od2 od1; do echo "== $1-$2 $k"; curl -s -m 15 "https://race.boatcast.jp/txt/$1/bc_smt_${k}_${D}_$1_$2.txt" | head -c 300; echo; done
done > odds_probe.txt 2>&1
