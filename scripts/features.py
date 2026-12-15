"""学習・予測用の特徴量。
展示前(pre): 番組表 + 過去成績から作った選手・場の成績
展示後(post): pre + 展示タイム・スタ展・体重/チルト・オリ展・sum理論
"""
import numpy as np, pandas as pd

KEY = ["date", "jcd", "rno"]
ORI = ["ori_lap", "ori_half", "ori_turn", "ori_str"]

def _prior(df, keys, cols, name, min_n=1):
    """keys単位で、前日までの累積(件数・平均)。当日以降の結果は使わない"""
    d = df.groupby(keys + ["date"])[cols].agg(["sum", "count"])
    d.columns = [f"{a}_{b}" for a, b in d.columns]
    d = d.groupby(level=list(range(len(keys)))).cumsum().reset_index()
    d = d.sort_values("date")
    out = {}
    res = []
    for c in cols:
        d[f"{name}_{c}"] = d[f"{c}_sum"] / d[f"{c}_count"].replace(0, np.nan)
    d[f"{name}_n"] = d[f"{cols[0]}_count"]
    keep = keys + ["date", f"{name}_n"] + [f"{name}_{c}" for c in cols]
    return d[keep]

def add_prior(base, hist, keys, cols, name):
    """base(予測したい行)に、hist の前日までの累積を付ける"""
    p = _prior(hist, keys, cols, name)
    p = p.rename(columns={"date": "_pd"})
    b = base.copy(); b["_d"] = pd.to_datetime(b["date"].astype(str)); p["_pd"] = pd.to_datetime(p["_pd"].astype(str))
    b = b.sort_values("_d"); p = p.sort_values("_pd")
    b = pd.merge_asof(b, p, left_on="_d", right_on="_pd", by=keys, allow_exact_matches=False, direction="backward")
    return b.drop(columns=["_d", "_pd"])

def in_race(df, col, asc=True, pref=None):
    pref = pref or col
    g = df.groupby(KEY)[col]
    df[pref + "_rk"] = g.rank(ascending=asc, method="min")
    df[pref + "_dev"] = df[col] - g.transform("mean")
    return df

def base_table(prog, res):
    df = prog.merge(res[KEY + ["boat", "toban", "finish", "fin_raw", "tenji_k", "course", "st", "st_f", "wind", "wave", "wind_dir", "weather"]],
                    on=KEY + ["boat", "toban"], how="left")
    df["win"] = (df["finish"] == 1).astype(int); df["top2"] = (df["finish"] <= 2).astype(int); df["top3"] = (df["finish"] <= 3).astype(int)
    df["cls_n"] = df["cls"].map({"A1": 4, "A2": 3, "B1": 2, "B2": 1})
    rc = df["race_class"].fillna("")
    df["rc_final"] = rc.str.contains("優勝").astype(int); df["rc_sel"] = rc.str.contains("選抜|特選|準優|選出|ドリーム|特賞").astype(int)
    add_grade(df)
    return df

GR_N = {"一般": 0, "G3": 1, "G2": 2, "G1": 3, "SG": 4}
def add_grade(df, gr=None):
    """グレード(0=一般,1=G3,2=G2,3=G1,4=SG)と女子戦。gr: 予測時に開催一覧から分かっていれば {jcd: "G1"}"""
    import importlib, os, sys
    sys.path.insert(0, os.path.dirname(__file__))
    from predict_day import guess_grade
    t = df["title"].fillna("") if "title" in df else pd.Series("", index=df.index)
    m = {x: guess_grade(x) for x in t.unique()}
    g = t.map(m)
    if gr:
        g = df["jcd"].astype(int).map(lambda j: gr.get(int(j))).fillna(g)
    df["gr_n"] = g.map(GR_N).fillna(0).astype(int)
    df["lady"] = t.str.contains("レディース|ヴィーナス|ビーナス|女子").astype(int)
    return df

def pre_features(df, hist):
    """hist: 過去の結果つき行(base_table)。df: 特徴量を付けたい行"""
    h = hist.dropna(subset=["finish"]).copy()
    h["st_v"] = h["st"].where(h["st_f"] == 0)
    df = add_prior(df, h, ["toban"], ["win", "top2", "top3", "st_v", "st_f"], "r")            # 選手の通算
    df = add_prior(df, h, ["toban", "boat"], ["win", "top2", "top3"], "rb")                    # 選手×枠
    df = add_prior(df, h, ["toban", "jcd"], ["win", "top3"], "rj")                             # 選手×場
    df = add_prior(df, h, ["jcd", "boat"], ["win", "top2", "top3"], "jb")                      # 場×枠
    df = add_prior(df, h.assign(mt=lambda x: x["motor"]), ["jcd", "mt"], ["win", "top3"], "mt") if False else df
    for c in ["nat_win", "nat_2r", "loc_win", "motor_2r", "boat_2r", "cls_n", "r_win", "r_top3", "r_st_v", "rb_win"]:
        df = in_race(df, c, asc=(c == "r_st_v"))
    return df

def sum_theory(df, pick=None):
    """sum理論: 一周 + 展示 + (直線 か まわり足 の、その場で効くほう1つ) を艇ごとに足し、6艇平均との差。
    マイナス(平均より小さい)ほど良い。pick: {jcd: "str" or "turn"}(無い場は直線、直線が無ければまわり足)。
    桐生は一周が無く半周なので半周×2で代用"""
    lap = df["ori_lap"].fillna(df["ori_half"] * 2)
    jc = df["jcd"].astype(int)
    choice = jc.map(lambda j: (pick or {}).get(int(j), (pick or {}).get(str(int(j)), "str")))
    third = np.where(choice == "turn", df["ori_turn"], df["ori_str"])
    third = pd.Series(third, index=df.index).fillna(df["ori_turn"].where(choice != "turn")).fillna(df["ori_str"].where(choice == "turn"))
    df["sum_third"] = choice
    df["sum_raw"] = (df["tenji"] + lap + third).where(df["tenji"].notna() & lap.notna() & third.notna())
    df["sum_dev"] = df["sum_raw"] - df.groupby(KEY)["sum_raw"].transform("mean")
    df["sum_rk"] = df.groupby(KEY)["sum_raw"].rank(method="min")
    return add_sum2(df)

def add_sum2(df):
    lap = df["ori_lap"].fillna(df["ori_half"] * 2)
    # 12/15: 新しいsum(sum2)。展示・一周・まわり足・直線を、2023〜2025年で1着に効いた重みで足す(秒あたり 展示1 : 一周0.10 : まわり足0.16 : 直線0.22)。
    #   今のsum(3つを同じ重み)は一周の差でほぼ決まってしまうが、実際は展示が一番効く。場ごとの重みにしても全場共通より良くならなかったので全場共通。
    #   欠けているタイムはレース平均と同じ(差0)とみなす。展示が無ければ出さない。
    W2 = {"tenji": 1.0, "lap": 0.103, "ori_turn": 0.155, "ori_str": 0.224}
    s2 = 0
    for c, w in W2.items():
        v = lap if c == "lap" else df[c]
        s2 = s2 + (v - v.groupby([df[k] for k in KEY]).transform("mean")).fillna(0) * w
    df["sum2_dev"] = s2.where(df["tenji"].notna())
    df["sum2_rk"] = df.groupby(KEY)["sum2_dev"].rank(method="min")
    return df

def post_features(df, w=None):
    for c in ORI + ["tenji", "ex_st", "ex_course", "ex_f", "adj", "tilt", "weight"]:
        if c not in df: df[c] = np.nan
    df["tenji"] = df["tenji"].fillna(df.get("tenji_k")) if "tenji" in df else df.get("tenji_k")
    df = in_race(df, "tenji")
    if "ex_st" in df:
        df = in_race(df, "ex_st")
        df["ex_course_diff"] = df["ex_course"] - df["boat"]   # 前づけ(マイナス)・枠なり(0)
    for c in ORI:
        if c in df: df = in_race(df, c)
    if "weight" in df:
        df["w_diff"] = df["weight"] - df["bweight"]
    df = sum_theory(df, w)
    from slit import add_slit   # 12/7: スリットアラート(となり・その内側の艇との展示タイム・スタート・sumの差)
    return add_slit(df)

PRE = ["boat", "jcd", "gr_n", "lady", "dist", "age", "bweight", "cls_n", "nat_win", "nat_2r", "loc_win", "loc_2r", "motor_2r", "boat_2r", "rc_final", "rc_sel",
       "r_n", "r_win", "r_top2", "r_top3", "r_st_v", "r_st_f", "rb_n", "rb_win", "rb_top2", "rb_top3", "rj_n", "rj_win", "rj_top3",
       "jb_win", "jb_top2", "jb_top3"] + [f"{c}_{s}" for c in ["nat_win", "nat_2r", "loc_win", "motor_2r", "boat_2r", "cls_n", "r_win", "r_top3", "r_st_v", "rb_win"] for s in ("rk", "dev")]
POST_T = ["tenji", "tenji_rk", "tenji_dev", "ex_course", "ex_course_diff", "ex_st", "ex_st_rk", "ex_st_dev", "ex_f", "adj", "tilt", "w_diff"]
POST_O = [f"{c}{s}" for c in ORI for s in ("", "_rk", "_dev")] + ["sum_dev", "sum_rk"]
# 12/6夜: モーター指数(選手の強さを除いたモーターの成績)と調子指数(モーターの分を除いた選手の最近の成績)。scripts/motor_index.py
MI = ["mi_win", "mi_top3", "mi_n", "fi_win", "fi_top3", "fi_n", "mi_top3_rk", "mi_top3_dev", "fi_top3_rk", "fi_top3_dev"]
PRE = PRE + MI
# 12/7: スリットアラート。scripts/slit.py
from slit import SLIT  # noqa: E402
POST_T = POST_T + SLIT
