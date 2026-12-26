"""Re-search the joint Volt-VAR limits for the reference pairs.
Use --flow to solve annually after restoring inputs and reproducing base tables.
Without --flow only saved numerical tables are used.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
out=Path(__file__).resolve().parent/'results'
key=['net','year','k']
steps=(1049,1050,1051)
def read(name):return pd.read_csv(out/(name+'.csv'))
def requests():
    sample=read('rating_reference_pairs').query('test==1')
    r=read('resolution').query('c==1').merge(sample[key+['pick']],on=key,validate='m:1')
    assert len(r)==2*len(sample) and r.pass0.eq(1).all()
    return r.sort_values(key+['m'])
def solve(t):
    import engine as e
    d=e.make(t.net,t.k,t.m,t.year,30,1.02)
    ix=np.arange(len(d['L']))
    a=e.series(d,1,1.,ix)
    req=e.envelope(a)
    assert not e.fail(req,e.limits(d,'joint')).any()
    j=a[:,0].argmax()
    ranking=np.r_[j,t.tpeak,t.tvuf,t.joint_next_time,a.argmax(0),a[:,1].argmin()]
    pref=np.unique(ranking[np.isfinite(ranking)].astype(int))
    order=np.r_[pref,np.setdiff1d(ix,pref,assume_unique=True)]
    assert np.array_equal(np.sort(order),ix)
    rows=[]
    for voltage in steps:
        lim=e.limits(d,'joint')
        lim[0]=voltage/1000.
        z,vals,count,checks,w=e.find(*e.args(d),1,order.copy(),lim,800)
        assert len(w)==800-z and z<800
        if z>=0:
            assert len(vals)==len(ix) and not e.fail(e.envelope(vals),lim).any()
        if voltage==1050:assert abs(z/100.-t.joint)<1e-10
        row=dict(net=t.net,year=t.year,k=t.k,m=t.m,n=t.n,pick=t.pick,ceiling=lim[0],request_peak=req[0],
              request_export_at_peak_kW=a[j,5],pv_at_peak_kW=d['solar'][j].sum(),
              baseline_pass=int(t.base_peak<=lim[0]),request_pass=int(req[0]<=lim[0]),
              maximum=z/100. if z>=0 else np.nan,next_fail=e.metrics[w[-1,1]] if z>=0 else 'empty',
              steps_rejected=len(w),checks=checks)
        rows.append(row)
    return rows
def reflow(jobs):
    import engine as e
    r=requests()
    for year in r.year.unique():e.data(year,30)
    for net in r.net.unique():e.feeder(net)
    tasks=list(r.itertuples(index=False))
    rows=solve(tasks[0])
    with ThreadPoolExecutor(jobs) as workers:
        for i,values in enumerate(workers.map(solve,tasks[1:]),2):
            rows.extend(values)
            if i%50==0:print('Solved',i,flush=True)
    pd.DataFrame(rows).to_csv(out/'voltage_review.csv',index=False,float_format='%.14g')
def table(x):
    left=x[x.m==0].set_index(key)
    right=x[x.m==1].set_index(key).loc[left.index]
    assert left.index.is_unique and (left.pick==right.pick).all()
    g=((right.maximum-left.maximum)*left.n).round(6)
    w=pd.DataFrame({'pass0':left.baseline_pass.eq(1)&right.baseline_pass.eq(1),
        'pass1':left.request_pass.eq(1)&right.request_pass.eq(1),
        'loss':(g*(1-2*left.pick)).clip(lower=0),'random':g.abs()/2,
        'distinct':g.abs().gt(0),'pick':left.pick,'request_gap':left.request_peak-right.request_peak})
    assert ((w.request_gap>0)==w.pick).all() and w.request_gap.abs().min()>1e-8
    return w
def check():
    a=read('voltage_review')
    assert not a.duplicated(key+['m','ceiling']).any()
    assert a.groupby(key+['m']).size().eq(3).all()
    assert set(a.ceiling)=={s/1000 for s in steps}
    assert (a.steps_rejected==800-a.maximum.fillna(-.01).mul(100).round()).all()
    test=a.pivot(index=key+['m'],columns='ceiling',values='maximum').fillna(-1)
    assert (np.diff(test,axis=1)>=0.).all()
    r=requests()
    q=read('probe_runs').query("x==1 and kind=='probe' and c==1")
    r=r.merge(q[key+['m','peak']].rename(columns={'peak':'pv1_peak'}),on=key+['m'],validate='1:1')
    u=a.merge(r[key+['m','joint','base_peak','pv1_peak','n','pick']],on=key+['m','pick','n'],validate='m:1')
    assert len(u)==len(a) and u[u.ceiling==1.05].eval('maximum == joint').all()
    np.testing.assert_allclose(u.request_peak,u.pv1_peak,rtol=0,atol=1e-10)
    assert (u.baseline_pass==(u.base_peak<=u.ceiling)).all() and (u.request_pass==(u.pv1_peak<=u.ceiling)).all()
    tabs={v:table(m) for v,m in a.groupby('ceiling')}
    ref=tabs[1.05]
    common=pd.concat([t.pass0 & t.pass1 for t in tabs.values()],axis=1).all(axis=1)
    wrong=[]
    for v,t in tabs.items():
        for n,keep in [('eligible',t.pass0&t.pass1),('common',common)]:
            g=t.loc[keep]
            assert g.loss.notna().all()
            print(v,n,'pass0',t.pass0.sum(),'pass1',t.pass1.sum(),'n',len(g),'distinct',g.distinct.sum(),
                 'wrong',g.loss.gt(0).sum(),'large',g.loss.ge(1).sum(),'sum',round(g.loss.sum(),5),
                 'mean',g.loss.mean(),'random',g.random.mean())
        wrong.append(t.loss.gt(0)&common)
    print('Wrong throughout',pd.concat(wrong,axis=1).all(axis=1).sum())
    print('PASS. Plans and descending searches:',len(a)//len(steps),len(a))
    return tabs,common
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('--flow',action='store_true')
    p.add_argument('--jobs',type=int,default=8)
    opt=p.parse_args()
    if opt.flow:reflow(opt.jobs)
    check()
