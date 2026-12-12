import pandas as pd,numpy as np
from scipy.optimize import minimize
f=pd.read_parquet('data/feat.parquet',columns=['date','jcd','rno','boat','tenji','ori_lap','ori_half','ori_turn','ori_str','ex_course','win'])
f=f[(f.date>=20250101)&f.win.notna()&f.tenji.notna()].copy()
K=['date','jcd','rno']
f['lap']=f.ori_lap.fillna(f.ori_half*2)
# 1号艇(枠)と他の差: 周回展示で1号艇は引き波がない
print('1号艇の一周 - 他の平均', round((f[f.boat==1].lap.mean()-f[f.boat!=1].lap.mean()),3), ' 展示', round(f[f.boat==1].tenji.mean()-f[f.boat!=1].tenji.mean(),3),' まわり足',round(f[f.boat==1].ori_turn.mean()-f[f.boat!=1].ori_turn.mean(),3),' 直線',round(f[f.boat==1].ori_str.mean()-f[f.boat!=1].ori_str.mean(),3))
S=['tenji','lap','ori_turn','ori_str']
tr=f[f.date<20260101]
off={c: tr.groupby('boat')[c].mean()-tr[c].mean() for c in S}   # 枠ごとの有利(周回展示の引き波など)
for c in S: f[c+'_a']=f[c]-f.boat.map(off[c])
for c in S:
    g=f.groupby(K)[c+'_a']; f['z_'+c]=-(f[c+'_a']-g.transform('mean'))/g.transform('std').replace(0,np.nan)
    f['z_'+c]=f['z_'+c].fillna(0).clip(-3,3)
f['course']=f.ex_course.fillna(f.boat).astype(int).clip(1,6)
C=pd.get_dummies(f.course,prefix='c').astype(float).drop(columns='c_1')
Z=f[['z_'+c for c in S]].values; X=np.c_[Z,C.values]
rid=f.groupby(K).ngroup().values; y=f.win.values
def nll(w,m):
    z=X[m]@w; r=rid[m]; e=np.exp(z-pd.Series(z).groupby(r).transform('max').values); p=e/pd.Series(e).groupby(r).transform('sum').values
    return -np.log(np.clip(p[y[m]==1],1e-9,1)).mean()
m1=(f.date<20260101).values; m2=~m1
w0=np.zeros(X.shape[1]); r0=minimize(lambda w:nll(np.r_[np.zeros(4),w[4:]],m1),w0,method='L-BFGS-B'); wc=r0.x
r=minimize(lambda w:nll(w,m1),w0,method='L-BFGS-B'); w=r.x
print('重み(展示・一周・まわり足・直線)',np.round(w[:4],3))
wb=np.r_[np.zeros(4),wc[4:]]
print('2026 コースだけ',round(nll(wb,m2),4),' +新加速',round(nll(w,m2),4))
f['pw_raw']=Z@w[:4]
sd=f.loc[m1,'pw_raw'].std(); f['power']=70+10*f.pw_raw/sd
t=f[m2].copy(); t['prk']=t.groupby(K).power.rank(ascending=False,method='first')
base=t.groupby('course').win.mean()
print(t.groupby(['course','prk']).win.mean().unstack().round(3).to_string())
print('パワー1位の1着率', round(t[t.prk==1].win.mean(),3),' 同じコースの平均', round(t[t.prk==1].course.map(base).mean(),3))
import json; json.dump({'w':list(map(float,w[:4])),'sd':float(sd),'off':{c:{int(k):round(float(v),4) for k,v in off[c].items()} for c in S}},open('/tmp/kasoku.json','w'))
