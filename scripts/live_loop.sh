#!/bin/bash
# 常駐: 2分おきに今日(夜は翌日)のボートを予測して keiba-scraper の main:docs/boat に出す。5時間40分で次の自分に引き継ぐ
set -u
START=$(date +%s)
git config --global user.name "github-actions[bot]"; git config --global user.email "github-actions[bot]@users.noreply.github.com"
git clone -q --depth 1 -b main "https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" site_repo
while [ $(( $(date +%s) - START )) -lt 20400 ]; do
  H=$(TZ=Asia/Tokyo date +%H); HM=$(TZ=Asia/Tokyo date +%H%M)
  if [ "$HM" -ge 2050 ]; then   # ナイターの最終(締切20:40ごろ)が終わったら翌日に切り替え D=$(TZ=Asia/Tokyo date -d tomorrow +%F); else D=$(TZ=Asia/Tokyo date +%F); fi
  if [ "$H" -ge 1 ] && [ "$H" -lt 7 ]; then sleep 600; continue; fi   # 深夜は休み
  if python scripts/predict_day.py "$D" out_site --fetch > log.txt 2>&1; then
    tail -1 log.txt
    mkdir -p site_repo/docs/boat && cp out_site/index.html out_site/data.json site_repo/docs/boat/
    ( cd site_repo && git add docs/boat && { git diff --cached --quiet || git commit -qm "ボート予測 $(TZ=Asia/Tokyo date '+%m-%d %H:%M')"; } \
      && for i in 1 2 3; do git pull -q --rebase origin main && git push -q origin HEAD:main && break; sleep 5; done )
  else
    tail -3 log.txt
  fi
  sleep 120
done
gh workflow run boat_live.yml --ref boat -R "$GITHUB_REPOSITORY" || gh api -X POST "repos/$GITHUB_REPOSITORY/actions/workflows/boat_live.yml/dispatches" -f ref=boat
