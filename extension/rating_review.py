"""Matched test-rating and screen comparisons.

Run without arguments to reconstruct tables from local simulation records.
With --flow, also recompute the one-step neighbours of newly tied limits
and remove only the export constraint on the affected layouts.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/'results'
K=['net','year','k']
def read(name):
    return pd.read_csv(OUT/(name+'.csv'))
def save(frame,name):
    frame.to_csv(OUT/('rating_'+name+'.csv'),index=False)
def gap_table(runs):
    """Sign convention is capacity of plan 1 minus that of plan 0."""
    wide=runs.set_index(K+['m','c']).unstack(['m','c'])
    assert len(wide)==864 and (runs.minutes==30).all()
    ranks=pd.DataFrame(index=wide.index)
    for screen in ('upper','joint'):
        arr=wide[screen]
        resolved=arr.notna().all(axis=1)&arr.max(axis=1).lt(8.)
        u=(arr[1,0]-arr[0,0]).round(2)
        v=(arr[1,1]-arr[0,1]).round(2)
        ranks[screen]=np.select([~resolved,u*v<0,u*v==0],['unresolved','reversed','tied'],default='same')
        ranks[screen+'_U']=u
        ranks[screen+'_V']=v
    matched=ranks.loc[(ranks.upper!='unresolved')&(ranks.joint!='unresolved')]
    labels=['same','reversed','tied','unresolved']
    tab=pd.crosstab(ranks.upper,ranks.joint).reindex(index=labels,columns=labels,fill_value=0)
    lost=matched[(matched.upper=='reversed')&(matched.joint=='tied')]
    save(ranks.reset_index(),'screens')
    save(tab.add_prefix('joint_').rename_axis(index='upper').reset_index(),'transition')
    # Select at pair level, retaining ties but excluding empty and ceiling cases.
    base=wide.pass0.min(axis=1).eq(1)&(ranks.joint!='unresolved')
    print(tab)
    return base[base].index,lost

def probe_rows(source,keys):
    # The two plans are evaluated under Volt-VAR. Require unambiguous peaks.
    q=source.set_index(keys+['m']).unstack('m')
    rows=pd.DataFrame(index=q.index)
    rows['passed']=q.passed.eq(1).all(axis=1)
    rows['distinct']=q.joint[0].ne(q.joint[1])
    rows['peak_delta']=q.peak[0]-q.peak[1]
    assert rows.peak_delta.abs().min()>=1e-8
    rows['pick']=rows.peak_delta.gt(0).astype(int)
    rows['diff_kW']=((q.joint[1]-q.joint[0])*q.n[0]).round(4)
    chosen=q.joint[0].where(rows.pick==0,q.joint[1])
    rows['loss']=((q.joint.max(axis=1)-chosen)*q.n[0]).round(4)
    assert (rows.loss>=0).all() and q.n[0].eq(q.n[1]).all()
    return rows

def summarize(t,cohort,test,**info):
    d=t.distinct
    w=t.loss.gt(0)
    return dict(cohort=cohort,test=test,**info,pairs=len(t),distinct=d.sum(),wrong=w.sum(),
        n1=t.loss.ge(1).sum(),mean_kW=t.loss.mean(),max_kW=t.loss.max(),sum_kW=t.loss.sum().round(4),
        mean_distinct_kW=t.loc[d,'loss'].mean(),mean_wrong_kW=t.loc[w,'loss'].mean(),
        random_kW=t.diff_kW.abs().mean()/2)

def reference(runs,base):
    test=read('probe_runs').query("kind=='probe' and c==1").copy()
    test['test']=test.label
    assert (test.test==test.x).all()
    test['passed']=test.steps.eq(0)
    test=test.merge(runs[runs.c==1][K+['m','joint']],on=K+['m'],validate='m:1')
    assert np.allclose(test.endpoint,test.joint)
    rows=probe_rows(test,K+['test'])
    rows=rows.loc[rows.index.droplevel('test').isin(base)&(rows.index.get_level_values('test')<=4)].copy()
    assert len(rows)==len(base)*4 and rows.xs(1,level='test').passed.all()
    rows['common']=rows.groupby(level=K).passed.transform('all')
    summaries=[]
    for label,group in [('all',rows),('passing',rows[rows.passed]),
                        ('common',rows[rows.common]),('excluded',rows[~rows.common])]:
        for rating,t in group.groupby(level='test'):
            summaries.append(summarize(t,label,rating))
    summary=pd.DataFrame(summaries)
    save(rows.reset_index(),'reference_pairs')
    save(summary,'reference')
    print(summary.round(5).to_string(index=False))
    return rows

def voltage(rows):
    raw=read('factorial').query("X==3 and T==5 and I==50")
    ids=raw.groupby(K).joint.agg(['count','max'])
    valid=ids[(ids['count']==12)&(ids['max']<8)].index
    zero=raw.groupby(K).pass0.min().eq(1)
    clean=valid.intersection(zero[zero].index)
    t=read('tap_probes')
    assert t.groupby(K).size().eq(42).all() and set(t.set_index(K).index)==set(valid)
    a=t.merge(raw[raw.c==1][K+['m','tap','joint']],on=K+['m','tap'],validate='m:1',suffixes=('','_orig'))
    assert len(a)==len(t) and np.allclose(a.joint,a.joint_orig)
    z=probe_rows(t,K+['tap','test'])
    z=z.loc[z.index.droplevel(['tap','test']).isin(clean)].copy()
    z['pass3']=z.groupby(level=K+['test']).passed.transform('all')
    base=z.xs(1,level='test').xs(1.02,level='tap')
    base=base[base.pass3].index
    assert base.isin(rows.index.droplevel('test')).all()
    sub=z[z.index.droplevel(['tap','test']).isin(base)&z.index.get_level_values('test').isin([1,2,3,4])].copy()
    sub['common']=sub.groupby(level=K).passed.transform('all')
    # Both tables independently evaluated the 1.02 pu cases.
    a=sub.xs(1.02,level='tap')
    b=rows.loc[a.index]
    for f in ['passed','distinct','pick','loss']:
        np.testing.assert_array_equal(a[f],b[f])
    summary=[]
    for label,frame in [('all',sub),('passing',sub[sub.passed]),('pass3',z[z.pass3]),
                        ('common',sub[sub.common])]:
        for (tap,test),t in frame.groupby(level=['tap','test']):
            summary.append(summarize(t,label,test,tap=tap))
    summary=pd.DataFrame(summary)
    save(sub.reset_index(),'three_pairs')
    save(summary,'three')
    print(summary.query("cohort=='pass3' and tap==1.04").round(5).to_string(index=False))

def export_test(runs,lost):
    """Test the entire following step, then search without the export cap."""
    from engine import make,limits,fail,envelope,series,metrics,args as flow_args,find
    from concurrent.futures import ThreadPoolExecutor
    selected=runs.set_index(K).loc[lost.index].reset_index()
    selected['tied_mode']=selected.groupby(K+['c']).joint.transform('nunique').eq(1)
    assert len(selected)==4*len(lost)
    def solve(row):
        d=make(row.net,row.k,row.m,row.year,30,1.02)
        assert row.n==len(d['p'])
        lim=limits(d,'joint')
        order=np.arange(len(d['L']))
        key=dict(net=row.net,year=row.year,k=row.k,m=row.m,c=row.c,tied_mode=row.tied_mode,
                 joint=row.joint,upper=row.upper,steps=len(order))
        # Verify the claimed passing boundary independently from the stored flag.
        accepted=envelope(series(d,row.c,row.joint,order))
        assert not fail(accepted,lim).any()
        np.testing.assert_allclose(accepted,[getattr(row,'joint_'+m) for m in metrics],atol=1e-9,rtol=1e-10)
        # Check *all* constraints for the full year even if the first test fails.
        next_kw=round(row.joint+.01,2)
        after=series(d,row.c,next_kw,order)
        breaches=fail(envelope(after),lim)
        assert breaches.any()
        key['next_kw']=next_kw
        key['next_export_excess_kW']=after[:,5].max()-lim[5]
        key['next_export_halfhours']=int((after[:,5]>lim[5]).sum())
        key.update({'next_fail_'+m:int(flag) for m,flag in zip(metrics,breaches)})
        # A looser upper-voltage-only maximum bounds every feasible rating.
        # Use the same search as the primary analysis, changing one limit only.
        relieved=lim.copy()
        relieved[5]=np.inf
        start=int(round(row.upper*100))
        end,records,_,_,witnesses=find(*flow_args(d),row.c,order.copy(),relieved,start)
        assert end>=round(row.joint*100) and len(witnesses)==start-end
        assert len(records)==len(order) and not fail(envelope(records),relieved).any()
        key['no_export_cap']=end/100
        key['no_cap_next_failure']=metrics[witnesses[-1,1]] if len(witnesses) else 'peak'
        return key
    jobs=list(selected.itertuples(index=False))
    first=solve(jobs[0])
    with ThreadPoolExecutor(max_workers=4) as pool:
        out=pd.DataFrame([first]+list(pool.map(solve,jobs[1:])))
    wide=out.set_index(K+['m','c']).no_export_cap.unstack(['m','c'])
    u=(wide[1,0]-wide[0,0]).round(2)
    v=(wide[1,1]-wide[0,1]).round(2)
    modes=pd.DataFrame(dict(gap_U=u,gap_V=v,classification=np.select(
        [u*v<0,u*v==0],['reversed','tied'],default='same')),index=wide.index)
    tied=out[out.tied_mode]
    failures=tied.filter(regex='^next_fail_')
    print('Next step failures for tied endpoints:')
    print(failures.sum())
    print('Patterns after removing the export cap:')
    print(modes.classification.value_counts())
    save(out,'export')
    save(modes.reset_index(),'export_pairs')

if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python with assertions enabled.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flow',action='store_true',help='Also recompute the reversals that became ties. Requires prepared meter arrays.')
    args=parser.parse_args()
    runs=read('resolution')
    base,lost=gap_table(runs)
    rows=reference(runs,base)
    voltage(rows)
    if args.flow:
        export_test(runs,lost)
