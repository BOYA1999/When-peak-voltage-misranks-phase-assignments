"""Paired decisions, feasibility, and conditional losses. Process the annual simulation records."""
import pandas as pd,numpy as np
from pathlib import Path
from itertools import combinations
out=Path(__file__).resolve().parent/'results'
g=pd.read_csv(out.parent/'grid'/'strata.csv').set_index('net')
def join(t):
    for col in ['cohort','path_length_stratum','impedance_stratum','service_count_stratum','weighted_stratum']:
        t[col]=t.net.map(g[col]).fillna('CIGRE')
    return t
def pairs(t,factors=False):
    keys=['net','year','k','n']+(['tap','T','X','I'] if factors else ['panel','ids','minutes'])
    data=t.set_index(keys+['m','c']).sort_index()
    p=data[['peak','pass0','pass5','joint']+([] if factors else ['upper'])].unstack(['m','c'])
    assert p.shape[0]*4==len(t)
    r=pd.DataFrame(index=p.index)
    def sig(a):return np.where(abs(a)<1e-8,0,np.sign(a))
    u=sig(p['peak',0,0]-p['peak',1,0]); v=sig(p['peak',0,1]-p['peak',1,1])
    r['peak_flip']=u*v<0
    r['zero_ok']=p.pass0.min(axis=1).eq(1)
    r['controlled_pass']=p.pass5[0,1]+p.pass5[1,1]
    blocks=[]
    for screen in (['joint'] if factors else ['upper','joint']):
        a=p[screen]
        t=r.copy()
        t['screen']=screen
        t['empty']=a.isna().any(axis=1)
        t['ceiling']=a.max(axis=1).eq(8)
        t['ok']=~(t['empty']|t['ceiling'])
        t['resolved_v']=a[0,1].lt(8)&a[1,1].lt(8)
        t['one_feas_v']=a[0,1].isna()^a[1,1].isna()
        t['miss_one_v']=t.one_feas_v&(((v==1)&a[1,1].isna())|((v==-1)&a[0,1].isna()))
        for c,letter in enumerate(['U','V']):
            t['gap'+letter]=(a[1,c]-a[0,c]).round(2)
        t['flip']=t.ok & (t.gapU*t.gapV<0)
        t['flip10']=t.flip & (abs(t.gapU)>=.10) & (abs(t.gapV)>=.10)
        t['tied']=t.ok & ((t.gapU==0)|(t.gapV==0))
        t['tieV']=t.ok & (t.gapV==0)
        t['miss_flip']=t.flip&~t.peak_flip
        t['loss_v_all']=np.where(t.resolved_v,(abs(t.gapV)-v*t.gapV)/2,np.nan)
        for name,choice in [('random',0),('uncontrolled',u),('at_test',v),('usize',np.sign(t.gapU))]:
            t['loss_'+name]=np.where(t.ok,(abs(t.gapV)-choice*t.gapV)/2,np.nan)
        t['wrong']=t.ok & (v*t.gapV<0)
        t['tie_selector']=t.ok & (v==0)
        t['wrong10']=t.wrong & (abs(t.gapV)>=.10)
        blocks.append(t.reset_index())
    r=pd.concat(blocks,ignore_index=True)
    for c in [z for z in r if z.startswith('loss_')]:r[c]=(r[c]*r.n).round(4)
    return join(r)
def stats(p):
    a=p[p.ok]
    z=a[a.zero_ok]
    v=a.loss_at_test
    return dict(layouts=len(p),peak_flip=p.peak_flip.sum(),empty=p['empty'].sum(),ceiling_only=(~p['empty']&p.ceiling).sum(),
       ok=len(a),tied=a.tied.sum(),tieV=a.tieV.sum(),flip=a.flip.sum(),flip10=a.flip10.sum(),miss_flip=a.miss_flip.sum(),
       zero_ok=len(z),zero_flip=z.flip.sum(),zero_wrong=z.wrong.sum(),zero_loss=z.loss_at_test.mean(),
       wrong=a.wrong.sum(),wrong10=a.wrong10.sum(),wrong_1kw=(v>=1).sum(),tie_selector=a.tie_selector.sum(),
       both5_pass=(a.controlled_pass==2).sum(),neither5_pass=(a.controlled_pass==0).sum(),one=p.one_feas_v.sum(),miss_one=p.miss_one_v.sum(),
       resolved_v=p.resolved_v.sum(),mean_v_all=p.loss_v_all.mean(),mean_random=a.loss_random.mean(),mean_u=a.loss_uncontrolled.mean(),
       mean_v=v.mean(),mean_usize=a.loss_usize.mean(),mean_if_wrong=a.loc[a.wrong,'loss_at_test'].mean(),max_v=v.max(),
       q95_v=v.quantile(.95),p95_error=a.loc[a.wrong,'loss_at_test'].quantile(.95))
def grouped(p,by,fun=stats):
    return pd.DataFrame([dict(zip(by,key if isinstance(key,tuple) else [key]),**fun(q)) for key,q in p.groupby(by)])
def case_summary(z):
    h=z.hourly.notna();b=z.joint.notna()
    r=z[h]; f=r.bad_steps>0
    return dict(cases=len(z),hourly=h.sum(),half=b.sum(),both=(h&b).sum(),onlyhr=(h&~b).sum(),onlyhalf=(~h&b).sum(),
                false=f.sum(),lower=(f&r.joint.notna()).sum(),clean=(r.pass0==1).sum(),false_clean=(f&r.pass0.eq(1)).sum(),
                med_hours=r.loc[f,'bad_steps'].median()/2,**{c:int((r[c]>0).sum()) for c in r if c.startswith('bad_')})
def main():
    tab=pd.read_csv(out/'runs.csv')
    p=pairs(tab);p.to_csv(out/'pairs.csv',index=False)
    for f in [[],['net'],['cohort'],['year'],['panel'],['panel','year'],['path_length_stratum'],['impedance_stratum'],['service_count_stratum'],['weighted_stratum']]:
        grouped(p,['minutes','screen']+f).to_csv(out/('decision_'+('_'.join(f) or 'overall')+'.csv'),index=False)
    base=tab.set_index(['net','year','k','m','c','panel','ids'])
    z=base[base.minutes==30].copy();h=base[base.minutes==60]
    z['hourly']=h.joint;z['hourly0']=h.pass0
    assert z.replay_kw.fillna(-1).eq(z.hourly.fillna(-1)).all() and z.bad_steps.notna().eq(z.hourly.notna()).all()
    z=join(z.reset_index())
    z['haspilot']=z.ids.str.split().apply(lambda a:bool(set(a)&pilot))
    z.to_csv(out/'resolution.csv',index=False)
    summ=[dict(group='all',value='all',**case_summary(z))]
    for group in ['net','year','cohort','panel','haspilot','c','pass0']:
        for ident,q in z.groupby(group):summ.append(dict(group=group,value=ident,**case_summary(q)))
    pd.DataFrame(summ).to_csv(out/'risk.csv',index=False)
    masks=z.ids.str.get_dummies(sep=' ')
    influence=[]
    for id in masks:
        no=z[masks[id]==0]
        influence.append(dict(id=id,appears=masks[id].sum(),**case_summary(no)))
    pd.DataFrame(influence).to_csv(out/'influence.csv',index=False)
    for y in range(2010,2013):
        a=z[(z.year==y)&(z.panel=='annual')].drop_duplicates(['net','k'])
        with np.load(out.parent/'profiles'/f'au{y}.npz') as panel:
            assert set(map(int,' '.join(a.ids).split()))==set(panel['ids'])
    # Matched comparisons per layout and same calendar years or resolution
    rows=[]
    for name,q in p.groupby('screen'):
        for col,a,b,sub,idx in [('minutes',60,30,q,['net','year','k','ids'])]+[('year',a,b,q[(q.minutes==30)&(q.panel=='fixed')],['net','k','ids']) for a,b in combinations(range(2010,2013),2)]:
            A=sub[sub[col]==a].set_index(idx).sort_index();B=sub[sub[col]==b].set_index(idx).sort_index()
            assert A.index.equals(B.index)
            yes=A.ok&B.ok
            rows.append(dict(screen=name,dimension=col,from_value=a,to_value=b,layouts=len(A),both=yes.sum(),
                changed=((A.gapV*B.gapV<0)&yes).sum(),a_only=(A.ok&~B.ok).sum(),b_only=(~A.ok&B.ok).sum(),
                a_flip=(A.flip&yes).sum(),b_flip=(B.flip&yes).sum(),both_flip=(A.flip&B.flip&yes).sum()))
    pd.DataFrame(rows).to_csv(out/'matched.csv',index=False)
    print(grouped(p,['minutes','screen']).T.round(3))
    print(case_summary(z))
def sensitivity():
    s=pd.read_csv(out/'factorial.csv')
    q=pd.read_csv(out/'runs.csv').query('minutes==30')
    cols=['net','year','k','m','c']
    x=s.query('tap==1.02 and T==5 and X==3 and I==50').set_index(cols).sort_index()
    y=q.set_index(cols).sort_index()
    assert len(x)==3456 and x.index.equals(y.index)
    for key in ['peak','joint','pass0','pass5']:assert np.allclose(x[key],y[key],rtol=0,atol=1e-12,equal_nan=True),key
    f=pairs(s,True)
    f.to_csv(out/'factorial_pairs.csv',index=False)
    sets=['tap','T','X','I']
    g=grouped(f,sets)
    a=f.query('tap==1.02 and T==5 and X==3 and I==50').set_index(['net','year','k']).sort_index()
    diff=[]
    for key,sub in f.groupby(sets):
        b=sub.set_index(['net','year','k']).sort_index()
        both=a.ok & b.ok
        change=(a.gapV*b.gapV<0)&both
        diff.append(dict(zip(sets,key),common=both.sum(),v_changed=change.sum(),flip_here=(both&b.flip).sum(),flip_ref=(both&a.flip).sum()))
    g=g.merge(pd.DataFrame(diff),on=sets)
    g.to_csv(out/'scenarios.csv',index=False)
    print('54 settings checked',g[['ok','flip','flip10','wrong','mean_v','v_changed']].agg(['min','max']))
if __name__=='__main__':
    import json
    pilot=set(map(str,json.loads((out.parent/'profiles'/'pilot.json').read_text())))
    main()
    if (out/'factorial.csv').exists():sensitivity()
