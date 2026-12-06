# 公式の直前情報ページの見本を保存
for jr in "24 11" "07 11"; do set -- $jr
curl -s -m 20 -A "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36" -H "Accept-Language: ja" "https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno=$((10#$2))&jcd=$1&hd=$(TZ=Asia/Tokyo date +%Y%m%d)" -o bi_$1_$2.html
done
ls -la
