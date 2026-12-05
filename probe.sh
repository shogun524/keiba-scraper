UA="Mozilla/5.0"
for k in b k; do K=$(echo $k | tr a-z A-Z); curl -sS -m 30 -A "$UA" -o ${k}261204.lzh -w "$k %{http_code} %{size_download} %{time_total}\n" "https://www1.mbrace.or.jp/od2/$K/202612/${k}261204.lzh"; done | tee times.txt
