"""Review sensitivity. Keep the same layouts and require a passing baseline and a feasible 1 kW test."""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent
out=ROOT/'results'
def read(f):return pd.read_csv(out/(f+'.csv'))
keys=['net','year','k']
def panel():
    results=read('factorial_pairs').query('T==5 and X==3 and I==50')
    ref=results.pivot(index=keys,columns='tap',values='ok').all(axis=1)
    clean=results.pivot(index=keys,columns='tap',values='zero_ok').all(axis=1)
    z=read('tap_probes').query('test==1')
    ok=z.groupby(keys).passed.sum().eq(6)
    keep=ref[ref].index.intersection(clean[clean].index).intersection(ok[ok].index)
    d=z.set_index(keys).loc[keep].reset_index()
    assert len(d)==len(keep)*6 and d.passed.min()==1
    t=d.set_index(keys+['tap','n','m']).unstack('m')
    a=t.joint[1]-t.joint[0];g=t.peak[0]-t.peak[1]
    s=pd.DataFrame(index=t.index)
    s['preferred']=np.where(abs(g)<1e-8,-1,(g>0).astype(int))
    assert min(abs(g))>=1e-8
    s['gap']=a.round(2);s['peak_gap']=g
    s['loss']=((a.abs()-a*np.sign(g))/2*t.index.get_level_values('n')).round(4)
    s['random']=(a.abs()/2*t.index.get_level_values('n')).round(4)
    s['distinct']=s.gap!=0;s['wrong']=s.loss>0
    s=s.reset_index()
    s.to_csv(out/'matched_feasible.csv',index=False)
    rows=[]
    for tap,d in s.groupby('tap'):
        drop=[d[d.net!=name].loss.mean() for name in d.net.unique()]
        rows.append(dict(tap=tap,circuits=d.net.nunique(),pairs=len(d),distinct=d.distinct.sum(),wrong=d.wrong.sum(),
                  at_least_1=(d.loss>=1).sum(),at_least_01=((abs(d.gap)>=.1)&d.wrong).sum(),
                  mean_kW=d.loss.mean(),max_kW=d.loss.max(),random_kW=d.random.mean(),omit_min=min(drop),omit_max=max(drop)))
    summary=pd.DataFrame(rows)
    summary.to_csv(out/'matched_feasible_summary.csv',index=False)
    print(summary.round(5).to_string(index=False))
    print('eligible across sources',list(sorted(s.net.unique())))
    return summary
def replay():
    r=read('resolution')
    o=r[r.hourly.notna() & r.joint.isna()]
    missing=o[o.hourly0==1]
    print('Zero PV split',len(o),len(missing),len(o)-len(missing))
    for q in (o,missing):
        print('violations, not mutually exclusive', (q.base_service_A>50).sum(),(q.base_phase_A>5000*q.n/(3*np.where(q.net.isin(['C','R']),400,416)/np.sqrt(3))).sum(),(q.base_vmin<.95).sum())
    print('5 kW minimum peak export per service',min(r.export_kw/r.n))
    b=read('same_choice').query('zero_ok')
    d=read('probe_runs').query('kind=="probe" and label==1').set_index(keys).loc[b.set_index(keys).index].reset_index()
    assert len(d)==2*len(b) and d.steps.max()==0
    top=d.sort_values('peak').drop_duplicates(keys).merge(r.query('c==1')[keys+['m','joint','hourly','pass0']],on=keys+['m'],validate='1:1')
    best=d.groupby(keys).endpoint.max()
    top=top.set_index(keys).sort_index()
    top['loss_1']=((best-top.joint)*top.n).round(4)
    top['hour_gap']=((top.hourly-top.joint)*top.n).round(4)
    assert top.pass0.min()==1
    assert top.hour_gap.notna().all()
    print('Same eligible layouts, 1 kW',top[['loss_1','hour_gap']].agg(['count','mean','median','max',lambda x: (x>0).sum(),lambda x:(x>=1).sum()]).round(5))
    print('hour excess > choice, <, eq',(top.hour_gap>top.loss_1).sum(),(top.hour_gap<top.loss_1).sum(),(top.hour_gap==top.loss_1).sum())
    top.to_csv(out/'matched_hour_1kw.csv')

def capacity_curve():
    """Sweep both assignments on the eligible layout with the largest loss."""
    from engine import make,series
    reference=read("rating_reference_pairs").query("test==1 and passed")
    case=reference.loc[reference.loss.idxmax()]
    key=(case.net,int(case.year),int(case.k))
    limits=read("resolution").query("c==1").set_index(keys).sort_index().loc[[key]]
    assert len(limits)==2 and limits.m.nunique()==2
    endpoints=limits.joint.dropna().mul(100).round().astype(int).to_numpy()
    hourly=limits.hourly.dropna().mul(100).round().astype(int).to_numpy()
    sizes=np.unique(np.r_[np.arange(50,351,10),endpoints,endpoints+1,hourly,500])
    rows=[]
    for m in (0,1):
        state=make(key[0],key[2],m,key[1],30,1.02)
        order=np.arange(len(state['L']))
        for x in sizes/100.:
            peak=series(state,1,x,order)[:,0].max()
            rows.append([m,x,peak])
    pd.DataFrame(rows,columns=['m','x','peak']).to_csv(out/'example.csv',index=False)

if __name__=='__main__':
    panel()
    replay()
    capacity_curve()
