UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
g(){ curl -sSL -m 30 -A "$UA" -o "$1" -w "$1 %{http_code} %{size_download}\n" "$2"; }
g bc_top.html "https://race.boatcast.jp/"
g bc_www.html "https://www.boatcast.jp/"
g before.html "https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno=12&jcd=02&hd=20261205"
g index.html "https://www.boatrace.jp/owpc/pc/race/index?hd=20261205"
g toda.html "https://www.boatrace-toda.jp/"
# boatcast のJSから読み込み先を探す
for u in $(grep -oE '(src|href)="[^"]+\.js[^"]*"' bc_top.html bc_www.html 2>/dev/null | sed -E 's/.*="([^"]+)"/\1/' | head -15); do
  case "$u" in http*) url="$u";; //*) url="https:$u";; /*) url="https://race.boatcast.jp$u";; *) url="https://race.boatcast.jp/$u";; esac
  g "js_$(basename "${u%%\?*}")" "$url"
done
grep -ohE '[a-zA-Z0-9_/.-]*(oriten|orig|tenji|txt)[a-zA-Z0-9_/.{}$-]*' js_* 2>/dev/null | sort -u | head -80 > js_hits.txt
