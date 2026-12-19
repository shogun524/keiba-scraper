#!/bin/bash
# 常駐: 2分おきに今日(夜は翌日)のボートを予測して keiba-scraper の main:docs/boat に出す。5時間40分で次の自分に引き継ぐ
set -u
START=$(date +%s); LASTPUSH=0
git config --global user.name "github-actions[bot]"; git config --global user.email "github-actions[bot]@users.noreply.github.com"
git clone -q --depth 1 -b main "https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" site_repo
# 12/18: その日の番組表(mbraceのB)は取れないことがあるので、取れたら boat ブランチに保存して、起動し直したときも使えるようにする
save_b() { local f="raw/B/$(TZ=Asia/Tokyo date +%Y)/b$(TZ=Asia/Tokyo date +%y%m%d).lzh"
  if [ -f "$f" ] && { ! git ls-files --error-unmatch "$f" >/dev/null 2>&1 || ! git diff --quiet -- "$f"; }; then   # 12/19: 取り直して場が増えたときも保存
    git add "$f" && git commit -qm "番組表 $(TZ=Asia/Tokyo date +%m-%d)" && for i in 1 2 3; do git pull -q --rebase origin boat && git push -q origin HEAD:boat && break; sleep 5; done
  fi; }
# 12/14: モーターの素質指数に、前日までのまだ足していない日を足す(サイトの day_*.json から)。変わったら boat ブランチに保存
if python scripts/motor_pure_update.py site_repo/docs/boat && ! git diff --quiet -- snap/motor_pure.json; then
  git add snap/motor_pure.json && git commit -qm "モーター素質指数 $(TZ=Asia/Tokyo date +%m-%d)" && for i in 1 2 3; do git pull -q --rebase origin boat && git push -q origin HEAD:boat && break; sleep 5; done
fi
# 前日の結果ページ用(day_前日.json)がなければ一度だけ作る
# 12/18: 最終レース(ナイターの12R)の結果が入る前に翌日へ切り替わっていたため、結果が欠けている日(7日前まで)も作り直す
T0=$(TZ=Asia/Tokyo date +%F)
lack() { python3 -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if any(not R.get('res') for R in d.get('races',[])) else 1)" "$1" 2>/dev/null; }
for k in 7 6 5 4 3 2 1 0; do
  DD=$(TZ=Asia/Tokyo date -d "$k days ago" +%F); f="site_repo/docs/boat/day_$DD.json"
  if [ -f "$f" ] && { [ "$DD" = "$T0" ] || ! lack "$f"; }; then continue; fi
  [ ! -f "$f" ] && [ $k -gt 1 ] && continue
  if python scripts/predict_day.py "$DD" "out_$DD" --fetch > log0.txt 2>&1; then
    if [ -f "$f" ] && ! python3 -c "import json,sys;n=lambda p:sum(1 for R in json.load(open(p))['races'] if R.get('res'));sys.exit(0 if n(sys.argv[2])>n(sys.argv[1]) else 1)" "$f" "out_$DD/data.json"; then continue; fi   # 結果が増えたときだけ置き換える
    mkdir -p site_repo/docs/boat && cp "out_$DD/data.json" "site_repo/docs/boat/day_$DD.json"
    ( cd site_repo && git add docs/boat && git commit -qm "ボート結果 $DD" && for i in 1 2 3; do git pull -q --rebase origin main && git push -q origin HEAD:main && break; sleep 5; done )
  fi
done
# 12/8: 公式の直前情報を横で取り続ける(返事が遅いので予測とは別に)
( while true; do [ -f site_repo/docs/boat/data.json ] && python scripts/official_poller.py site_repo/docs/boat/data.json; sleep 5; done ) > poller.log 2>&1 &
while [ $(( $(date +%s) - START )) -lt 20400 ]; do
  H=$(TZ=Asia/Tokyo date +%H); HM=$(TZ=Asia/Tokyo date +%H%M)
  # 今日の最終レース(ミッドナイトは23時近い)の締切+10分を過ぎたら翌日に切り替え
  D=$(python scripts/pick_day.py 2>/dev/null | tail -1)
  if [ "$H" -ge 0 ] && [ "$H" -lt 7 ] && [ "$H" != "00" ]; then sleep 600; continue; fi   # 深夜は休み
  if BOAT_SITE=site_repo/docs/boat python scripts/predict_day.py "$D" out_site --fetch > log.txt 2>&1; then
    save_b
    tail -1 log.txt; grep -h "^TIME" log.txt | tr '\n' ' '; echo
    # 12/13: 締切10分前の通知(ntfy のトピック boatai-a81cd01be9)。イン飛びそう・人気のA級が負けそう・穴党A/Bのレースを全部送る。
    #        通知が詰まっても予測を止めないよう、20秒で打ち切る
    timeout 20 node scripts/notify.js out_site/index.html out_site/data.json "notified_$D.json" boatai-a81cd01be9 > notify.log 2>&1 || echo "通知が時間切れ"; tail -3 notify.log
    # 12/17: 送った通知の記録もサイトに置く(レースに「通知」のラベルを出す)
    mkdir -p site_repo/docs/boat && { [ -f "notified_$D.json" ] && cp "notified_$D.json" site_repo/docs/boat/ || true; }
    mkdir -p site_repo/docs/boat && cp out_site/index.html out_site/data.json out_site/racers.json site_repo/docs/boat/ && { [ -f out_site/lead_racer.json ] && cp out_site/lead_racer.json site_repo/docs/boat/ || true; } && cp out_site/data.json "site_repo/docs/boat/day_$D.json"
    ( cd site_repo && git add docs/boat && { git diff --cached --quiet || git commit -qm "ボート予測 $(TZ=Asia/Tokyo date '+%m-%d %H:%M')"; } )
    # 12/8: サイト(GitHub Pages)の反映には1分ほどかかり、その間に次を送ると反映が取り消される(20秒おきに送っていたら10分に1回しか反映されなかった)。
    #       反映の途中なら送らずに次の回にまとめる(ただし前に送ってから150秒たったら送る)
    NOW=$(date +%s); BUSY=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs?per_page=6" --jq '[.workflow_runs[]|select(.name|test("pages"))|select(.status!="completed")]|length' 2>/dev/null || echo 0)
    if [ "${BUSY:-0}" = "0" ] || [ $(( NOW - ${LASTPUSH:-0} )) -ge 150 ]; then
      ( cd site_repo && for i in 1 2 3; do git pull -q --rebase origin main && git push -q origin HEAD:main && break; sleep 5; done ) && LASTPUSH=$NOW
      echo "送信 (反映中だった: $BUSY)"
    fi
  else
    tail -3 log.txt
  fi
  sleep 3   # 12/7: 直前情報が出たらすぐ拾えるように、ほぼ続けて回す
done
gh workflow run boat_live.yml --ref boat -R "$GITHUB_REPOSITORY" || gh api -X POST "repos/$GITHUB_REPOSITORY/actions/workflows/boat_live.yml/dispatches" -f ref=boat
