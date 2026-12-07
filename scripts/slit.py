"""スリットアラート(12/7): となり(1つ内側)・その内側(2つ内側)・1つ外側の艇との比較。
並びは展示の進入コース(なければ枠)。差はどれも「自分 − となり」(マイナス=自分のほうが速い/良い)。
  tj_in1, tj_in2, tj_out1 : 展示タイムの差           st_in1, st_in2, st_out1 : スタート展示のタイミングの差
  sm_in1, sm_in2          : sum理論の値の差(sum_raw: 1周+展示+直線or回り足)
  slit_tj  : 展示タイムが1つ内側より0.10秒以上速い         slit_st  : スタート展示が1つ内側より0.10以上早い
  slit_both: 両方                                         wall_in1: 1つ内側のほうが展示タイムもスタートも速い(壁)
"""
import numpy as np, pandas as pd

SLIT = ["tj_in1", "tj_in2", "tj_out1", "st_in1", "st_in2", "st_out1", "sm_in1", "sm_in2", "slit_tj", "slit_st", "slit_both", "wall_in1"]
KEY = ["date", "jcd", "rno"]


def add_slit(df):
    df = df.copy()
    c = df["ex_course"].where(df["ex_course"].notna(), df["boat"]) if "ex_course" in df else df["boat"]
    df["_c"] = c.astype(float)
    tj = df["tenji"] if "tenji" in df else pd.Series(np.nan, index=df.index)
    st = df["ex_st"] if "ex_st" in df else pd.Series(np.nan, index=df.index)
    sm = df["sum_raw"] if "sum_raw" in df else pd.Series(np.nan, index=df.index)
    base = df[KEY + ["_c"]].assign(_tj=tj.values, _st=st.values, _sm=sm.values)
    for nm, off in (("in1", -1), ("in2", -2), ("out1", 1)):
        nb = base.assign(_c=base["_c"] - off).rename(columns={"_tj": "n_tj", "_st": "n_st", "_sm": "n_sm"})
        m = df[KEY + ["_c"]].merge(nb.drop_duplicates(KEY + ["_c"]), on=KEY + ["_c"], how="left")
        df["tj_" + nm] = tj.values - m["n_tj"].values
        df["st_" + nm] = st.values - m["n_st"].values
        if nm != "out1":
            df["sm_" + nm] = sm.values - m["n_sm"].values
    df["slit_tj"] = (df["tj_in1"] <= -0.10).astype(float).where(df["tj_in1"].notna())
    df["slit_st"] = (df["st_in1"] <= -0.10).astype(float).where(df["st_in1"].notna())
    df["slit_both"] = ((df["tj_in1"] <= -0.05) & (df["st_in1"] <= -0.05)).astype(float).where(df["tj_in1"].notna() & df["st_in1"].notna())
    df["wall_in1"] = ((df["tj_in1"] > 0) & (df["st_in1"] > 0)).astype(float).where(df["tj_in1"].notna() & df["st_in1"].notna())
    return df.drop(columns=["_c"])
