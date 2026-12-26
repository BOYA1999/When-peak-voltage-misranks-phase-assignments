"""Re-evaluate the principal 1-kW comparisons, then verify critical endpoints with unreduced Newton flow."""
from engine import *
from independent import original_buses,snapshot,LIMITS
import pandas as pd
keys=['net','year','k']
def hourly(job):
    net,y,k,m=job
    d=make(net,k,m,y,60)
    env=envelope(series(d,1,1.,np.arange(len(d['L']))))
    return dict(net=net,year=y,k=k,m=m,peak60=env[0],pass60=not fail(env,limits(d,'joint')).any())
def check(row):
    net,k,year,m,tap,xmax=row
    d=make(net,k,m,year,30,tap)
    threshold=limits(d,'joint')
    rows=[]
    for x,stage in [(1.,'test'),(xmax,'admitted'),(round(xmax+.01,2),'rejected')]:
        f=series(d,1,x,np.arange(len(d['L'])))
        e=(f/threshold-1)*np.array([1,-1,1,1,1,1,1])
        t,j=(int(f[:,0].argmax()),0) if stage=='test' else np.unravel_index(e.argmax(),e.shape)
        assert (e.max()>0)==(stage=='rejected')
        v,err,bal,it,q=snapshot(net,original_buses(net,d),d['p'],d['base'],d['L'][t],d['solar'][t],1,x,tap)
        assert np.all(abs(v-f[t])<LIMITS) and err<1e-7 and bal<1e-3
        assert fail(v,threshold).any()==(stage=='rejected')
        if stage=='rejected': assert fail(v,threshold)[j]
        rows.append(dict(net=net,year=year,k=k,tap=tap,m=m,endpoint=xmax,x=x,stage=stage,t=int(t),metric=metrics[j],peak=v[0],
                         value=v[j],limit=threshold[j],deltaV=max(abs(v[:2]-f[t,:2])),kcl=err,balance_VA=bal))
    return rows
def run():
    for y in range(2010,2013):data(y,60)
    ref=pd.read_csv(OUT/'matched_hour_1kw.csv').set_index(keys)
    a=pd.read_csv(OUT/'matched_feasible.csv')
    high=a.loc[(a.tap==1.04)&a.wrong].set_index(keys)
    r=pd.read_csv(OUT/'resolution.csv').query('c==1').set_index(keys).loc[ref.index].reset_index()
    jobs=list(r[keys+['m']].itertuples(index=False,name=None))
    hourly(jobs[0])
    with ThreadPoolExecutor(8) as pool:H=pd.DataFrame(pool.map(hourly,jobs))
    H.to_csv(OUT/'hourly_selector_peaks.csv',index=False)
    t=r.merge(H,on=keys+['m'],validate='1:1').set_index(keys+['m']).unstack('m')
    assert abs(t.peak60[0]-t.peak60[1]).min()>1e-8
    pick=t.peak60[0]>t.peak60[1]
    h=t.joint[0].where(~pick,t.joint[1])
    out=pd.DataFrame(dict(m60=pick.astype(int),m30=ref.m,both_pass=t.pass60.all(axis=1),
                          loss60=((t.joint.max(axis=1)-h)*t.n[0]).round(4),
                          excess60=((t.hourly[0].where(~pick,t.hourly[1])-h)*t.n[0]).round(4)))
    out.to_csv(OUT/'hourly_selector_1kw.csv')
    print('cases, pass, changed, wrong, choice mean, excess mean',len(out),out.both_pass.sum(),(out.m60!=out.m30).sum(),(out.loss60>0).sum(),out.loss60.mean(),out.excess60.mean(),flush=True)
    f=pd.read_csv(OUT/'factorial.csv').query('T==5 and X==3 and I==50 and c==1')
    cases=pd.concat([f[f.tap==1.02].set_index(keys).loc[ref[ref.loss_1>0].index],f[f.tap==1.04].set_index(keys).loc[high.index]]).reset_index()
    assert len(cases)==2*(ref.loss_1.gt(0).sum()+len(high))
    tasks=list(cases[['net','k','year','m','tap','joint']].itertuples(index=False,name=None))
    with ThreadPoolExecutor(5) as pool:tab=pd.DataFrame([x for grp in pool.map(check,tasks) for x in grp])
    assert len(tab)==3*len(cases)
    paired=tab.query('stage=="test"').set_index(keys+['tap','m']).unstack('m')
    assert ((paired.peak[0]-paired.peak[1])*(paired.endpoint[0]-paired.endpoint[1])>0).all()
    tab.to_csv(OUT/'newton_1kw.csv',index=False)
    print('Checked incorrect 1 kW rankings, both limits and next steps.',tab.deltaV.max(),tab.kcl.max(),tab.balance_VA.max())
if __name__=='__main__':run()
