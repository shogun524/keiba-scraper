# 公式の直前情報ページの取得にかかる時間と結果
D=$(TZ=Asia/Tokyo date +%Y%m%d)
for jr in "3 6" "1 8" "12 7" "24 5"; do set -- $jr
  curl -s -m 30 -A "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36" -H "Accept-Language: ja" -o /tmp/o.html -w "$1-$2 http=%{http_code} time=%{time_total} size=%{size_download}\n" "https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno=$2&jcd=$(printf %02d $1)&hd=$D"
  grep -c "is-fs12" /tmp/o.html; grep -o "Access Denied" /tmp/o.html | head -1
done > official_time.txt 2>&1
