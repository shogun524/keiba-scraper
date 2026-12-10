# 12/10: mbrace が 403 を返すか調べる
for u in "https://www1.mbrace.or.jp/od2/B/202612/b261210.lzh" "https://www1.mbrace.or.jp/od2/K/202612/k261209.lzh" "https://www1.mbrace.or.jp/od2/B/202612/b261204.lzh" "https://www.boatrace.jp/owpc/pc/race/racelist?rno=1&jcd=23&hd=20261210"; do
  for ua in "Mozilla/5.0" "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"; do
    echo "$u | $ua | $(curl -s -o /dev/null -w '%{http_code} %{size_download}' -A "$ua" --max-time 20 "$u")"
  done
done > mbrace.txt 2>&1
curl -s -A "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120" --max-time 20 -o b261210.lzh "https://www1.mbrace.or.jp/od2/B/202612/b261210.lzh"; ls -la >> mbrace.txt
