"""Reproduce the paired comparisons and inspect net power at voltage peaks.
With --flow, rerun the selected plans at the larger joint limit of each pair.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent/'results'
K=['net','year','k']
def read(s):return pd.read_csv(out/(s+'.csv'))
def peaks():
    return read('common_rating_newton').query("metric=='peak'").rename(columns={'index':'interval'})
def compute(jobs):
    from engine import make, series
    from concurrent.futures import ThreadPoolExecutor
    a=read('voltage_review').query("ceiling==1.05 and m==pick")
    mx=read('voltage_review').query("ceiling==1.05").groupby(K).maximum.max().rename('x')
    a=a.join(mx,on=K).sort_values(K)
    def one(t):
        d=make(t.net,t.k,t.m,t.year,30,1.02)
        h=series(d,1,t.x,np.arange(len(d['L'])))
        i=int(h[:,0].argmax())
        return [t.net,t.year,t.k,t.m,t.x,i,h[i,0],h[i,5],d['solar'][i].sum()*t.x]
    with ThreadPoolExecutor(jobs) as pool:
        rows=list(pool.map(one,a.itertuples(index=False)))
    pd.DataFrame(rows,columns=K+['m','x','interval','peak_pu','export_at_peak_kW','pv_at_peak_kW']).to_csv(
        out/'expansion_power.csv',index=False,float_format='%.14g')
def check():
    r=read('resolution')
    a=read('rating_reference_pairs').query('test==1').copy()
    a['random']=a.diff_kW.abs()/2
    assert a.passed.all() and not a.duplicated(K).any()
    p=r.query('c==1').groupby(K).pass0.sum()
    print('Feasible plans at baseline',p.value_counts().to_dict())
    print('Baseline service-current exclusions',(r.groupby(K).base_service_A.max()>50).sum())
    z=a.groupby('net')[['loss','random']].mean()
    for label,t in [('all',a),('fixed',a[a.common]),('equal circuits',z)]:
        print(label,len(t),'mean',t.loss.mean(),'random',t.random.mean())
    for net in z.index:
        sub=z.drop(net)
        print('Equal circuits, omitted',net,sub.loss.mean(),sub.random.mean())
    faults=read('faults').query('T==5 and In_A==50')
    assert not faults.duplicated(['net','k','m']).any()
    f=faults.groupby(['net','k']).min_A.min()
    b=a.join(f,on=['net','k'])
    assert b.min_A.notna().all()
    ok=b[b.min_A>=500]
    print('500 A screen',len(ok),ok.loss.mean(),ok.random.mean())
    h=read('hourly_selector_1kw').merge(a,on=K,validate='1:1')
    assert len(h)==len(a) and h.both_pass.all() and (h.pick==h.m30).all()
    delta=h[h.m60!=h.m30]
    fixed=delta[delta.loss>0]
    harmed=delta[delta.loss60>0]
    print('Corrected, harmed, tied:',len(fixed),len(harmed),(~delta.distinct).sum())
    assert (fixed.loss60==0).all() and (harmed.loss==0).all()
    print('Changed choices',len(delta),'corrected',fixed.loss.sum(),'new losses',harmed.loss60.sum())
    # Household assignment and phase mapping repeat across years only in the matched panel.
    hist=a[(a.k<8)&(a.year<2012)].copy()
    hist.year+=1
    g=hist[K+['pick']].merge(r.query('c==1')[K+['pass0','joint','m']],on=K,validate='1:m')
    chosen=g[g.m==g.pick]
    assert len(hist)==len(chosen)
    both=g.groupby(K).pass0.sum()
    print('Carried baseline and missing limits',both.value_counts().to_dict(),chosen.joint.isna().sum())
    j=hist[K+['pick']].merge(a,on=K,validate='1:1',suffixes=('_prev',''))
    carried=np.where(j.pick_prev==j.pick,j.loss,j.diff_kW.abs()-j.loss)
    print('Carried decisions, distinct, changed, lost capacity, total loss:',len(j),j.distinct.sum(),(j.pick_prev!=j.pick).sum(),sum(carried>1e-7),carried.sum())
    print('Next year',len(hist),'paired eligible',len(j),'mean carried loss',carried.mean())
    v=read('voltage_review').query('ceiling==1.05')
    nr=v.groupby(K).request_export_at_peak_kW.max()
    print('Import peaks on both plans:',(nr<0).sum())
    ex=read('expansion_power')
    assert len(ex)==len(a) and not ex.duplicated(K).any()
    t=ex.merge(v.query("m==pick"),on=K+['m'],validate='1:1').merge(a[K+['loss','distinct']],on=K,validate='1:1')
    assert len(t)==len(a)
    np.testing.assert_allclose(t.x,v.groupby(K).maximum.max().loc[t.set_index(K).index],atol=1e-8,rtol=0)
    correct=t[t.loss==0].merge(r.query('c==1'),on=K+['m'],validate='1:1')
    np.testing.assert_allclose(correct.peak_pu,correct.joint_peak,atol=1e-9,rtol=0)
    print('Net export at expansion peak for ties, correct, small and large losses')
    for g in [t[~t.distinct],t[t.distinct&(t.loss==0)],t[(t.loss>0)&(t.loss<1)],t[t.loss>=1]]:
        print(len(g),(g.export_at_peak_kW>0).sum(),(g.request_export_at_peak_kW<0).sum())
    u=ex.merge(peaks(),on=K+['m','interval','x'],validate='1:1')
    assert len(u)==a.loss.gt(0).sum()
    np.testing.assert_allclose(u.peak_pu,u.newton,atol=1e-8,rtol=0)
    s=read('common_rating').merge(u,on=K+['m','x'],validate='1:1')
    np.testing.assert_allclose(s.peak_pu,s.alternative_peak,atol=1e-10,rtol=0)
    bad=s.query("m==pick and alternative_fail=='peak'").merge(read('common_rating').query('m!=pick').rename(columns={'alternative_peak':'peak_pu'}),on=K,suffixes=('','_other'),validate='1:1')
    print('Expansion export at peak, large losses',sum(bad.export_at_peak_kW>0),len(bad))
    print(bad[['net','year','k','export_at_peak_kW','peak_pu']].round(6).to_string(index=False))
    print('Violation and headroom',np.median(bad.peak_pu-1.05),np.median(1.05-bad.peak_pu_other))
    print('Small headroom count:',(1.05-bad.peak_pu_other<.0001).sum())
    print('PASS. Case weighting, fault threshold, hour selection, year transfer and power at peak.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions.')
    if '--flow' in sys.argv:compute(int(sys.argv[sys.argv.index('--jobs')+1]) if '--jobs' in sys.argv else 8)
    check()
