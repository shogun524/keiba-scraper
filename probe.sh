UA="Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1"
date -u > when.txt
curl -sSL -m 20 -A "$UA" -H "Accept-Language: ja" -o before_pc.html -w "pc %{http_code} %{size_download}\n" "https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno=8&jcd=23&hd=20261206" >> s.txt
curl -sSL -m 20 -A "$UA" -H "Accept-Language: ja" -o before_sp.html -w "sp %{http_code} %{size_download}\n" "https://www.boatrace.jp/owsp/sp/race/beforeinfo?rno=8&jcd=23&hd=20261206" >> s.txt
curl -sSL -m 20 -A "$UA" -o kb.html -w "kb %{http_code} %{size_download}\n" "https://kyoteibiyori.com/race_shusso.php?place_no=23&race_no=8&hiduke=20261206&slider=4" >> s.txt
