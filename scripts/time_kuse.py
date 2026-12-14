"""選手ごとのタイムのくせ(12/15検証用)。展示・一周・まわり足・直線・新加速・sum それぞれで
ふだんどれだけ良いタイムを出すか(h_)、タイムの割に来るか(c_)、良いタイムのとき来るか(cg_)、悪いタイムのとき来るか(cb_)を前日までで出す。
結果: 今のAIに入れても 1着logloss 1.1427→1.1426、SG・G1の1号艇負けAUCは0.644→0.639 で効かなかった(AIがもう取り込んでいる)。"""
import pandas as pd, numpy as np, json
K=['date','jcd','rno']
f=pd.read_parquet('data/feat.parquet',columns=K+['boat','toban','course','finish','win','top3','tenji','ori_lap','ori_half','ori_turn','ori_str','sum_dev','gr_n'])
f['jcd']=f.jcd.astype(int); f=f[f.groupby(K).boat.transform('size')==6].copy()
k=json.load(open('snap/kasoku.json'))
f['lap']=f.ori_lap.fillna(f.ori_half*2)
M=[('tj','tenji','tenji'),('lap','lap','lap'),('tn','ori_turn','ori_turn'),('sr','ori_str','ori_str')]
pw=0
for i,(nm,c,o) in enumerate(M):
    v=f[c]-f.boat.astype(str).map(k['off'][o]).astype(float)
    g=v.groupby([f.date,f.jcd,f.rno]); n=g.transform('count'); m=g.transform('mean'); sd=g.transform('std').replace(0,np.nan)
    z=(-(v-m)/sd).clip(-3,3).where(n>=3)
    f['z_'+nm]=z; pw=pw+z.fillna(0)*k['w'][i]
f['z_pw']=(pw/k['sd']).where(f.tenji.notna())   # 新加速(標準化)
f['z_sum']=-f.sum_dev   # 大きいほど良い
f=f.sort_values(['date','jcd','rno','boat']).reset_index(drop=True)
f.to_parquet('/tmp/kuse_base.parquet'); print(len(f), f[['z_tj','z_lap','z_tn','z_sr','z_pw','z_sum']].notna().mean().round(2).to_dict())

f=pd.read_parquet('/tmp/kuse_base.parquet')
f['crs']=f.course.fillna(f.boat).clip(1,6).astype(int)
ok=f.finish.notna()
MS=['tj','lap','tn','sr','pw','sum']
def prior(col, k, mask=None):
    """選手ごとの前日までの平均(kで0に寄せる)と件数"""
    x=f[[ 'toban','date']].copy(); v=f[col] if mask is None else f[col].where(mask)
    x['s']=v.fillna(0); x['n']=v.notna().astype(int)
    d=x.groupby(['toban','date'])[['s','n']].sum().groupby(level=0).cumsum()
    d=d.groupby(level=0).shift(1).fillna(0)   # 前日まで
    r=x[['toban','date']].merge(d.reset_index(),on=['toban','date'],how='left')
    return (r.s/(r.n+k)).values, r.n.values
tr=f.date<20260101
for m in MS:
    z=f['z_'+m]; b=pd.cut(z,[-9,-1.5,-1,-.5,0,.5,1,1.5,9],labels=False)
    f['zb_'+m]=b
    E=f[tr&ok&z.notna()].groupby(['crs','zb_'+m])[['top3','win']].mean()
    e=f[['crs','zb_'+m]].merge(E.reset_index(),on=['crs','zb_'+m],how='left')
    f['r3_'+m]=(f.top3-e.top3.values).where(ok&z.notna()); f['r1_'+m]=(f.win-e.win.values).where(ok&z.notna())
    f['h_'+m],f['hn_'+m]=prior('z_'+m,20)                       # ふだんタイムをどれだけ出すか
    f['c_'+m],_=prior('r3_'+m,40)                                # タイムの割に3着内に来るか(全体)
    f['cg_'+m],f['cgn_'+m]=prior('r3_'+m,25,mask=z>=0.5)         # 良いタイムを出したときに来るか
    f['cb_'+m],f['cbn_'+m]=prior('r3_'+m,25,mask=z<=-0.5)        # 悪いタイムのときに来るか
    print(m,'done',flush=True)
f.to_parquet('/tmp/kuse.parquet')
