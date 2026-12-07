#!/bin/bash
# 常駐: 2分おきに今日(夜は翌日)のボートを予測して keiba-scraper の main:docs/boat に出す。5時間40分で次の自分に引き継ぐ
set -u
START=$(date +%s)
git config --global user.name "github-actions[bot]"; git config --global user.email "github-actions[bot]@users.noreply.github.com"
git clone -q --depth 1 -b main "https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" site_repo
# 前日の結果ページ用(day_前日.json)がなければ一度だけ作る
Y=$(TZ=Asia/Tokyo date -d yesterday +%F); T0=$(TZ=Asia/Tokyo date +%F)
for DD in $Y $T0; do
  if [ ! -f "site_repo/docs/boat/day_$DD.json" ] && python scripts/predict_day.py "$DD" "out_$DD" --fetch > log0.txt 2>&1; then
    mkdir -p site_repo/docs/boat && cp "out_$DD/data.json" "site_repo/docs/boat/day_$DD.json"
    ( cd site_repo && git add docs/boat && git commit -qm "ボート結果 $DD" && for i in 1 2 3; do git pull -q --rebase origin main && git push -q origin HEAD:main && break; sleep 5; done )
  fi
done
while [ $(( $(date +%s) - START )) -lt 20400 ]; do
  H=$(TZ=Asia/Tokyo date +%H); HM=$(TZ=Asia/Tokyo date +%H%M)
  # 今日の最終レース(ミッドナイトは23時近い)の締切+10分を過ぎたら翌日に切り替え
  D=$(python scripts/pick_day.py 2>/dev/null | tail -1)
  if [ "$H" -ge 0 ] && [ "$H" -lt 7 ] && [ "$H" != "00" ]; then sleep 600; continue; fi   # 深夜は休み
  if BOAT_SITE=site_repo/docs/boat python scripts/predict_day.py "$D" out_site --fetch > log.txt 2>&1; then
    tail -1 log.txt; grep -h "^TIME" log.txt | tr '\n' ' '; echo
    mkdir -p site_repo/docs/boat && cp out_site/index.html out_site/data.json out_site/racers.json site_repo/docs/boat/ && cp out_site/data.json "site_repo/docs/boat/day_$D.json"
    ( cd site_repo && git add docs/boat && { git diff --cached --quiet || git commit -qm "ボート予測 $(TZ=Asia/Tokyo date '+%m-%d %H:%M')"; } \
      && for i in 1 2 3; do git pull -q --rebase origin main && git push -q origin HEAD:main && break; sleep 5; done )
  else
    tail -3 log.txt
  fi
  sleep 3   # 12/7: 直前情報が出たらすぐ拾えるように、ほぼ続けて回す
done
gh workflow run boat_live.yml --ref boat -R "$GITHUB_REPOSITORY" || gh api -X POST "repos/$GITHUB_REPOSITORY/actions/workflows/boat_live.yml/dispatches" -f ref=boat
