"""Compare two distinct capacity gaps on the same V plan and a common screen subset."""
import pandas as pd,numpy as np
from pathlib import Path
out=Path(__file__).resolve().parent/'results'
keys=['net','year','k']
def compare():
    a=pd.read_csv(out/'pairs.csv').query('minutes==30')
    q=a.query('screen=="joint" and ok').set_index(keys).sort_index()
    v=a.query('screen=="upper" and ok').set_index(keys).sort_index()
    keep=q.index.intersection(v.index)
    common=pd.DataFrame([dict(clean=clean,screen=name,ok=len(h),flip=h.flip.sum(),tied=h.tied.sum(),wrong=h.wrong.sum(),loss=h.loss_at_test.mean()) for clean in [0,1] for name,g in [('upper',v),('joint',q)] for h in [g.loc[keep] if clean==0 else g.loc[keep].query('zero_ok')]])
    common.to_csv(out/'common.csv',index=False)
    print(common)
    z=pd.read_csv(out/'resolution.csv').query('c==1').set_index(keys+['m']).unstack('m').loc[q.index]
    b=q[['n','panel','zero_ok','wrong','loss_at_test','gapV']].copy()
    assert ((z.peak[0]-z.peak[1]).abs()>=1e-8).all()
    b['pick']=(z.peak[0]>z.peak[1]).astype(int)
    for field in ['joint','hourly','bad_steps','pass0','pass5']:
        b[field]=z[field][0].where(b.pick==0,z[field][1])
    b['hour_gap']=((b.hourly-b.joint)*b.n).round(4)
    assert b.hour_gap.min()>=0 and b.hour_gap.notna().all()
    assert np.allclose((z.joint.max(axis=1)-b.joint)*b.n,b.loss_at_test)
    b.to_csv(out/'same_choice.csv')
    for g in (b,b[b.zero_ok]):
        print(len(g),(g.hour_gap>0).sum(),(g.hour_gap>=1).sum(),(g.hour_gap>g.loss_at_test).sum(),(g.loss_at_test>g.hour_gap).sum())
        print(g[['loss_at_test','hour_gap']].agg(['mean','median','max']).round(4))
    print(b[b.wrong].round(2).to_string())
    d=pd.read_csv(out/'influence.csv')
    o=pd.read_csv(out/'resolution.csv').query('pass0==1')
    print('Zero-pass', o.groupby('year').agg({'bad_steps':['count','median','max']}))
    s=pd.read_csv(out/'scenarios.csv')
    print(s.groupby('tap').agg({'ok':['min','max'],'flip':['min','max'],'flip10':['min','max'],'mean_v':['min','max'],'wrong':['min','max']}))
if __name__=='__main__':compare()
