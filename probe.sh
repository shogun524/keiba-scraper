UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
g(){ curl -sSL -m 30 -A "$UA" -o "$1" -w "$1 %{http_code} %{size_download} %{time_total}\n" "$2"; }
B="https://www.boatrace.jp/owpc/pc/race"
g odds3t.html "$B/odds3t?rno=9&jcd=19&hd=20261205"
g oddstf.html "$B/oddstf?rno=9&jcd=19&hd=20261205"
g result.html "$B/raceresult?rno=9&jcd=19&hd=20261205"
g odds3f.html "$B/odds3f?rno=9&jcd=19&hd=20261205"
g odds2tf.html "$B/odds2tf?rno=9&jcd=19&hd=20261205"
g oddsk.html "$B/oddsk?rno=9&jcd=19&hd=20261205"
