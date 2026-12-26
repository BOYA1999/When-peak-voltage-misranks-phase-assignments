"""Probe ratings in both feasible plans. Replay deliberate buffers directly, without assuming a feasible interval."""
from engine import *
from itertools import product
def one(job):
    r=job
    d=make(r.net,r.k,r.m,r.year,30,1.02)
    idx=np.arange(len(d['L']));lim=limits(d,'joint')
    out=[]
    def test(c,x):
        a=series(d,c,x,idx)
        flags=a>lim;flags[:,1]=a[:,1]<lim[1]
        return a[:,0].max(),flags.any(1).sum()
    key=dict(net=r.net,year=r.year,k=r.k,m=r.m,c=r.c,n=r.n,clean=r.pass0)
    if r.c and r.ok:
        for x in (1,2,3,4,5):
            peak,steps=test(r.c,float(x))
            if x==5:assert abs(peak-r.peak)<1e-12 and (steps==0)==r.pass5
            out.append(dict(key,kind='probe',label=x,x=x,peak=peak,steps=steps,endpoint=r.joint))
    if np.isfinite(r.hourly):
        for buffer in [0,1,5,10]:
            x=r.hourly*(1-buffer/100)
            peak,steps=test(r.c,x)
            if buffer==0:assert steps==r.bad_steps
            out.append(dict(key,kind='buffer',label=buffer,x=x,peak=peak,steps=steps,endpoint=r.joint))
    return out
def summary(a):
    rows=[]
    for x,g in a.query('kind=="probe"').groupby('label'):
        p=g.set_index(['net','year','k','n','m']).unstack('m')
        assert len(p)*2==len(g)
        gap=(p.endpoint[1]-p.endpoint[0]).round(2)
        choice=np.sign(p.peak[0]-p.peak[1]);choice[abs(p.peak[0]-p.peak[1])<1e-8]=0
        loss=((abs(gap)-choice*gap)/2*p.index.get_level_values('n')).round(4)
        both=p.steps.max(axis=1)==0
        zero=p.clean.min(axis=1)==1
        for name,mask in [('all',both|~both),('pass',both),('zero_pass',zero&both),('zero',zero)]:
            ix=mask&(gap!=0)
            rows.append(dict(kw=x,subset=name,pairs=mask.sum(),distinct=ix.sum(),both_pass=(mask&both).sum(),ties=(mask&choice.eq(0)).sum(),
               wrong=((choice*gap<0)&mask).sum(),total=loss[mask].sum(),mean=loss[mask].mean(),n1=(loss[mask]>=1).sum(),maximum=loss[mask].max()))
    pd.DataFrame(rows).to_csv(OUT/'probes.csv',index=False)
    rows=[]
    for x,g in a.query('kind=="buffer"').groupby('label'):
        for subset,h in [('all',g),('clean',g[g.clean==1]),('preexisting',g[g.clean==0]),('clean_V',g[(g.clean==1)&(g.c==1)])]:
            rows.append(dict(pct=x,subset=subset,cases=len(h),failed=(h.steps>0).sum(),failed_2hr=(h.steps>=4).sum(),
                failed_5hr=(h.steps>=10).sum(),median_h=h.steps.median()/2))
    pd.DataFrame(rows).to_csv(OUT/'buffers.csv',index=False)
def run(w):
    t=pd.read_csv(OUT/'resolution.csv')
    p=pd.read_csv(OUT/'pairs.csv').query('minutes==30 and screen=="joint"')
    t=t.merge(p[['net','year','k','ok']],on=['net','year','k'],validate='m:1')
    t=t[t.hourly.notna() | (t.ok&t.c.eq(1))]
    for y in range(2010,2013):data(y,30)
    jobs=list(t.itertuples(index=False))
    one(jobs[0]);rows=[];start=time.time()
    with ThreadPoolExecutor(w) as pool:
        for i,a in enumerate(pool.map(one,jobs)):
            rows.extend(a)
            if i%200==0:print(i,time.time()-start,flush=True)
    a=pd.DataFrame(rows);a.to_csv(OUT/'probe_runs.csv',index=False)
    summary(a)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 16)
