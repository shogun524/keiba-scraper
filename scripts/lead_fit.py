# 12/13: 先頭艇別(1着の艇を決めたとき、ほかの艇が2着・3着に来る率)の専用モデル。2023〜2025年で学習、2026年で確かめ
# 2026年 48198レース: 2着 外れ具合 AI(1着率から)1.4229・場の過去1.4668 → 1.3432、1位が当たる 41.3%→42.0% / 3着 1.4062・1.3495 → 1.2292、39.6%→42.2%
import pandas as pd,numpy as np,lightgbm as lgb
f=pd.read_parquet('data/feat.parquet')
f=f[(f.date>=20230101)&f.finish.notna()].copy()
K=['date','jcd','rno']
f['c']=f.ex_course.fillna(f.boat).astype(int)
f=f[f.groupby(K).boat.transform('size')==6]
w=f[f.finish==1][K+['c','boat']].rename(columns={'c':'wc','boat':'wb'})
s=f[f.finish==2][K+['c','boat']].rename(columns={'c':'sc','boat':'sb'})
f=f.merge(w,on=K).merge(s,on=K)
e=pd.read_parquet('data/st_eval.parquet',columns=K+['boat','p_今のAI']).rename(columns={'p_今のAI':'pai'})
f=f.merge(e,on=K+['boat'],how='left')
FE=['c','nat_win','nat_2r','loc_2r','motor_2r','boat_2r','cls_n','r_top2','r_top3','r_win','rb_top2','rb_top3','tenji_rk','tenji_dev','ex_st','ex_st_rk','ori_lap_rk','ori_turn_rk','ori_str_rk','sum_rk','nat_win_rk','motor_2r_rk','mi_top3','fi_top3','age','weight','wind','wave','jcd']
def prep(d,stage):
    d=d.copy()
    d['wc_']=d.wc; d['dc']=d.c-d.wc; d['adc']=(d.c-d.wc).abs(); d['inside']=(d.c<d.wc).astype(int)
    if stage==3: d['sc_']=d.sc; d['dc2']=d.c-d.sc
    return d
X2=prep(f[f.boat!=f.wb],2); X2['y']=(X2.finish==2).astype(int)
X3=prep(f[(f.boat!=f.wb)&(f.boat!=f.sb)],3); X3['y']=(X3.finish==3).astype(int)
def run(X,stage):
    F=FE+['wc_','dc','adc','inside']+(['sc_','dc2'] if stage==3 else [])
    tr=X[X.date<20260101]; te=X[X.date>=20260101].copy()
    m=lgb.train(dict(objective='binary',learning_rate=.05,num_leaves=63,min_data_in_leaf=200,feature_fraction=.8,verbose=-1),lgb.Dataset(tr[F],tr.y,categorical_feature=['jcd']),600)
    te['s']=m.predict(te[F]); te['p']=te.s/te.groupby(K).s.transform('sum')
    # 場の表: 場×1着(と2着)のコース×候補のコース
    key=['jcd','wc','c']+(['sc'] if stage==3 else [])
    tab=tr.groupby(key).y.mean().rename('tv'); te=te.join(tab,on=key); te['tv']=te.tv.fillna(te.groupby(K).tv.transform('mean')).fillna(.2); te['pv']=te.tv/te.groupby(K).tv.transform('sum')
    # AI(1着率)からのハーヴィル
    te['pa']=te.pai.fillna(.01); te['pa']=te.pa/te.groupby(K).pa.transform('sum')
    for nm,col in (('AI(1着率から)','pa'),('場・コースの過去','pv'),('新モデル','p')):
        top=te.loc[te.groupby(K)[col].idxmax()]; ll=-np.log(te.loc[te.y==1,col].clip(1e-4)).mean()
        print(f'{stage}着 {nm}: 1位が当たる {top.y.mean():.3f}  外れ具合 {ll:.4f}  レース {te[K].drop_duplicates().shape[0]}')
    return m,F
m2,F2=run(X2,2); m3,F3=run(X3,3)
m2.save_model('models/lead2.txt'); m3.save_model('models/lead3.txt')
import json; json.dump({'F2':F2,'F3':F3},open('models/lead_feats.json','w'))
