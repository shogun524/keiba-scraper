"""今日の最終レースの締切+30分を過ぎていれば翌日、まだなら今日の日付を出す(ミッドナイト開催があるため)"""
import sys, os, datetime as dt
sys.path.insert(0, os.path.dirname(__file__))
JST = dt.timezone(dt.timedelta(hours=9))
now = dt.datetime.now(JST); today = now.date()
try:
    from predict_day import program
    p = program(today)
    last = max(x for x in p["deadline"].dropna())
    t = dt.datetime.combine(today, dt.time(*map(int, last.split(":"))), JST) + dt.timedelta(minutes=30)  # 12/18: +10分だと最終レースの結果が入る前に翌日へ移っていた
    print(today if now < t else today + dt.timedelta(days=1))
except BaseException:
    print(today if now.hour < 21 else today + dt.timedelta(days=1))
