#!/usr/bin/env bash
# 11/25: 再学習の push とぶつかって止まった(git の名前未設定で merge できず)。名前を設定し、各コマンドに timeout も付けた
# 地方: 10分おきのオッズ更新を1つのジョブの中で回す(定期実行が間引かれて動かないため。11/16)
set -u
# 11/25: 名前が未設定だと、push がぶつかったときの merge/rebase が失敗して更新が止まる
git config user.name "keiba-ai-bot"; git config user.email "bot@example.com"
END=$(( $(date +%s) + ${LOOP_MINUTES:-330} * 60 ))
while [ "$(date +%s)" -lt "$END" ]; do
  H=$(TZ=Asia/Tokyo date +%H)
  DATE=$(TZ=Asia/Tokyo date +%Y-%m-%d)
  # 夜〜朝(22時〜10時)はオッズ更新をしない。6時40分を過ぎて今日の出馬表がまだなら、出馬表の取得を起こす(定期実行が間引かれるため。11/17)
  if [ "$H" -ge 22 ] || [ "$H" -lt 10 ]; then
    HM=$(TZ=Asia/Tokyo date +%H%M)
    if [ "$HM" -ge 0640 ] && [ "$H" -lt 10 ] && [ ! -f "scraper/scraped_data/${DATE}_racecards_raw.jsonl" ] && [ "${KICKED:-}" != "$DATE" ]; then
      git pull -q --rebase -X theirs || true
      if [ ! -f "scraper/scraped_data/${DATE}_racecards_raw.jsonl" ]; then gh workflow run scrape_and_predict.yml && echo "出馬表の取得を起動" && KICKED=$DATE; fi
    fi
    sleep 600; continue
  fi
  echo "=== $(TZ=Asia/Tokyo date +%H:%M) 更新 ==="
  # M6(南関東・試験)の結果づけ: 1日1回、前日までの払戻を取ってきてログに書き込む(11/20)
  if [ "${TALLIED:-}" != "$DATE" ] && [ -f docs/nar_m6_log.json ]; then
    timeout 120 gh release download nar-data --pattern nar_payouts.csv --dir /tmp --clobber 2>/dev/null && python pipeline/nar_m6_tally.py docs/nar_m6_log.json /tmp/nar_payouts.csv || true
    TALLIED=$DATE
  fi
  timeout 120 git pull -q --rebase -X theirs || { git rebase --abort; git fetch -q origin main; git reset -q --hard origin/main; }
  (cd scraper && timeout 420 python rescrape_near_deadline.py --date "$DATE" --window-min 10) || echo "[WARN] 再取得に失敗"
  JSONL="scraper/scraped_data/${DATE}_racecards_raw.jsonl"
  if [ -f "$JSONL" ]; then
    (cd model && timeout 300 python predict.py --input "../$JSONL") || echo "[WARN] 予想に失敗"
    mkdir -p docs/odds_history
    timeout 120 gh release download nar-odds --pattern "odds_${DATE}.csv" --dir docs/odds_history --clobber 2>/dev/null || true
    timeout 300 python pipeline/nar_odds_snapshot.py --date "$DATE" --window-min 120 || true
    [ -f "docs/odds_history/odds_${DATE}.csv" ] && timeout 120 gh release upload nar-odds "docs/odds_history/odds_${DATE}.csv" --clobber || true
    (cd model && timeout 300 python generate_dashboard.py --date "$DATE") || echo "[WARN] ダッシュボードに失敗"
    timeout 300 python tools/minami/build_site.py --date "$DATE" || echo "[WARN] 南関東サイトに失敗"   # 12/13 南関東限定サイト(docs/minami)
    git add scraper/scraped_data/ docs/
    if ! git diff --cached --quiet; then
      git -c user.name="keiba-ai-bot" -c user.email="bot@example.com" commit -q -m "オッズ更新: $(TZ=Asia/Tokyo date '+%Y-%m-%d %H:%M')"
      for i in 1 2 3 4; do timeout 60 git push -q && break; git fetch -q origin main; git merge -X ours --no-edit -q origin/main || { git merge --abort; sleep 5; }; done
    fi
  fi
  sleep 120   # 12/13: 10分おき→約3分おき(南関東だけになり1回が軽くなった)
done
# 次の回を起動する(夜も止めずにつなぎ、朝の出馬表の取得を起こすため。GITHUB_TOKEN の workflow_dispatch は新しい実行を作れる)
gh workflow run nar_day_loop.yml && echo "次の回を起動"
