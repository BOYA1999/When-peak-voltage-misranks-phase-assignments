"""Compare both plans at the higher of their joint capacities.

For selections with positive loss at 1 kW run this file in extension/
with --flow after the full replay to reconstruct all annual traces and the
independent peak / export snapshots. Without arguments, check local outputs.
"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
here=Path(__file__).resolve().parent
out=here/'results'
K=['net','year','k']
def load(s):return pd.read_csv(out/(s+'.csv'))
def calculations():
    from engine import make,series,envelope,limits,metrics,fail
    from independent import original_buses,snapshot,LIMITS
    group=load('rating_reference_pairs').query('test==1 and loss>0')
    r=load('resolution').query('c==1').set_index(K+['m'])
    data=[];checks=[]
    for t in group.itertuples(index=False):
        key=(t.net,t.year,t.k)
        high=float(r.loc[key+(1-t.pick,),'joint'])
        for m in (0,1):
            d=make(t.net,t.k,m,t.year,30,1.02)
            terminals=original_buses(t.net,d)
            lim=limits(d,'joint')
            item=dict(net=t.net,year=t.year,k=t.k,m=m,pick=t.pick,x=high)
            for x,name in [(1.,'request'),(high,'alternative')]:
                a=series(d,1,x,np.arange(len(d['L'])))
                vals=envelope(a)
                rejected=fail(vals,lim)
                assert rejected.any()==(name=='alternative' and m==t.pick)
                item[name+'_peak']=vals[0]
                item[name+'_export_per_service']=vals[5]/len(d['b'])
                item[name+'_fail']='|'.join(np.asarray(metrics)[rejected]) or 'none'
                item[name+'_high_intervals']=int((a[:,0]>lim[0]).sum())
                item[name+'_export_intervals']=int((a[:,5]>lim[5]).sum())
                # The 1 kW peak snapshots have also been checked in verify_decisions.py.
                # Check the peak of each plan at the common higher rating. Check the
                # export maximum separately for losses whose selected plan passes voltage.
                if name=='request':continue
                for j in ([0,5] if rejected.any() and not rejected[0] else [0]):
                    ti=int(a[:,j].argmax())
                    v,err,balance,it,_=snapshot(t.net,terminals,d['p'],d['base'],d['L'][ti],d['solar'][ti],1,x,1.02)
                    assert np.all(abs(v-a[ti])<LIMITS) and err<1e-7 and balance<1e-3
                    assert fail(v,lim)[j]==rejected[j]
                    checks.append(dict(net=t.net,year=t.year,k=t.k,m=m,x=x,metric=metrics[j],index=ti,
                        reduced=a[ti,j],newton=v[j],limit=lim[j],max_voltage_delta_pu=max(abs(v[:2]-a[ti,:2])),
                        residual_A=err,power_error_VA=balance))
            data.append(item)
    pd.DataFrame(data).to_csv(out/'common_rating.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'common_rating_newton.csv',index=False)
def verify():
    r=load('resolution')
    assert len(r)==3456
    j=r.pivot(index=K,columns=['c','m'],values='joint')
    u=r.pivot(index=K,columns=['c','m'],values='upper')
    pool=load('rating_reference_pairs').query('test==1').set_index(K)
    both=pool.index.intersection(u[u.notna().all(axis=1)&u.max(axis=1).lt(8)].index)
    limits=j.loc[pool.index]
    prod=(limits[0,1]-limits[0,0])*(limits[1,1]-limits[1,0])
    selected=pool.loc[pool.loss>0]
    assert np.all(selected.passed)
    a=load('common_rating').set_index(K+['m'])
    assert len(a)==2*len(selected) and a.index.is_unique
    snap=load('common_rating_newton')
    assert (snap.metric=='peak').sum()==len(a)
    assert not snap.duplicated(K+['m','metric']).any()
    assert snap.max_voltage_delta_pu.max()<1e-8 and snap.residual_A.max()<1e-7 and snap.power_error_VA.max()<1e-3
    for row in snap.itertuples(index=False):
        record=a.loc[(row.net,row.year,row.k,row.m)]
        assert row.x==record.x
        assert (row.reduced>row.limit)==(row.newton>row.limit)
        assert abs(row.newton-row.reduced)<(1e-8 if row.metric=='peak' else 1e-5)
        if row.metric=='peak':assert abs(row.reduced-record.alternative_peak)<1e-10
    picked=a.reset_index().query('m==pick').set_index(K).loc[selected.index]
    other=a.reset_index().query('m!=pick').set_index(K).loc[selected.index]
    assert (picked.m==selected.pick).all() and (picked.x==other.x).all()
    assert (picked.request_peak<other.request_peak).all()
    assert np.allclose(other.request_peak-picked.request_peak,selected.peak_delta.abs(),rtol=0,atol=1e-10)
    assert (other.alternative_fail=='none').all() and (a.request_fail=='none').all()
    assert (other.alternative_peak<=1.05).all()
    assert np.allclose(picked.x,limits.loc[selected.index,1].max(axis=1),atol=1e-10,rtol=0)
    major=selected.loss.ge(1)
    print('Shared pairs, compared plans and snapshots:',len(both),len(a),len(snap))
    print('Agreement between modes for the selected subset:', (prod.loc[selected.index]>0).sum())
    print(pd.crosstab(picked.alternative_fail,major))
    print('Selected peak minus alternative, pu:', (picked.alternative_peak-other.alternative_peak).groupby(major).agg(['min','max']))
    print('Max snapshot errors:',snap[['max_voltage_delta_pu','residual_A','power_error_VA']].max())
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable Python assertions')
    if '--flow' in sys.argv:calculations()
    verify()
