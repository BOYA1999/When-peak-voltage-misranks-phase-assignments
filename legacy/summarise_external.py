"""Rebuild all paired tables, with explicit ties, empty sets and grid ceilings."""
from engineering import *
from warnings import filterwarnings
filterwarnings('ignore',category=FutureWarning)
keys=['source','net','k','m','c']
P=keys[:3]
SC=['peak','upper','band','quality','thermal','current','joint','strict','relaxed','reference_fault5','reference_fault10']
def loadall():
    rows=[]
    for s in ('CA','AU','HR'):
        for net in NETS:
            f=OUT/f'{s}_{net}.csv'
            df=pd.read_csv(f)
            p=f.with_suffix('.eng.csv')
            if p.exists():
                g=pd.read_csv(p)
                df=df.merge(g,on=keys,validate='1:1')
                assert df.joint.fillna(-1).equals(df.reference.fillna(-1))
            assert len(df)==(512 if s=='CA' and net in ('R','C') else 256)
            rows.append(df)
    z=pd.concat(rows,ignore_index=True)
    assert (z.joint.fillna(-1)<=z.upper.fillna(-1)).all()
    return z
def paired(df,f):
    w=df.pivot(index=P,columns=['m','c'],values=f)
    w.columns=['U0','V0','U1','V1']
    d=w.copy()
    d['field']=f
    d['empty']=w.isna().any(axis=1)
    d['ceiling']=(w==8.).any(axis=1)&~d['empty']
    d['complete']=~d['empty']&~d.ceiling
    d['baseline']=df.groupby(P)['joint_pass0'].all()
    for c in 'UV':
        u=w[c+'0']-w[c+'1']
        d['d'+c]=(u.where(abs(u)>1e-8,0.) if f=='peak' else u.round(2)).where(d.complete)
    d['tie']=d.dU.mul(d.dV)==0
    d['flip']=d.dU.mul(d.dV)<0
    d['margin']=np.minimum(d.dU.abs(),d.dV.abs())
    d['strong']=d.flip&(d.margin>=(.001 if f=='peak' else .10))
    d['loss']=np.nan if f=='peak' else (d.dV.abs().where(d.flip,0.)*df.groupby(P).n.first()).where(d.complete)
    d['passflip']=d.flip&d.baseline
    d['passpair']=d.complete&d.baseline
    return d.reset_index()
def analyse():
    z=loadall()
    z.to_csv(OUT/'operating.csv',index=False)
    fields=[f for f in SC if f in z.columns]
    pairs=pd.concat([paired(z,f) for f in fields],ignore_index=True)
    pairs.to_csv(OUT/'pairs.csv',index=False)
    gb=['source','net','field']
    summary=pairs.groupby(gb,sort=False)[['empty','ceiling','complete','tie','flip','strong','passpair','passflip']].sum().reset_index()
    summary.to_csv(OUT/'summary.csv',index=False)
    print(summary[summary.field.isin(['peak','upper','joint'])].to_string(index=False))
    p=pairs.query("field in ['upper','joint','peak']").pivot(index=P,columns='field',values='flip')
    counts=p.groupby(['source','net']).sum()
    counts['missed']=(p.upper&~p.peak).groupby(['source','net']).sum()
    counts['persist']=(p.upper&p.joint).groupby(['source','net']).sum()
    counts.to_csv(OUT/'overlap.csv')
    match=z[z.source=='HR'].merge(z[z.source=='AU'],on=keys[1:],suffixes=['_hr','_au'],validate='1:1')
    match['peak_diff']=match.peak_au-match.peak_hr
    match['vuf_diff']=match.vuf_au-match.vuf_hr
    for f in ['upper','joint']:
        match[f+'_both']=match[[f+'_au',f+'_hr']].notna().all(1)&(match[[f+'_au',f+'_hr']].max(1)<8.)
        match[f+'_over']=(match[f+'_hr']-match[f+'_au']).round(2).where(match[f+'_both'])
        match[f+'_spurious']=match[f+'_au'].isna() & match[f+'_hr'].notna()
        match[f+'_hidden']=match[f+'_au'].notna() & match[f+'_hr'].isna()
    match.to_csv(OUT/'resolution_values.csv',index=False)
    t=pairs[pairs.source=='AU'].merge(pairs[pairs.source=='HR'],on=['net','k','field'],suffixes=['_au','_hr'])
    t['comparable']=t.complete_au&t.complete_hr
    t['bothflip']=t.flip_au&t.flip_hr
    for c in 'UV':
        t[c+'_swap']=t['d'+c+'_au']*t['d'+c+'_hr']<0
    t.to_csv(OUT/'resolution_pairs.csv',index=False)
    g=match.groupby('net')
    tab=g[['upper_both','upper_spurious','upper_hidden','joint_both','joint_spurious','joint_hidden']].sum()
    for f in ['upper_over','joint_over','vuf_diff','peak_diff']:
        tab[f+'_median']=g[f].median()
        tab[f+'_higher']=g[f].apply(lambda d:(d>1e-8).sum())
        tab[f+'_p95']=g[f].quantile(.95)
    tab.to_csv(OUT/'resolution.csv')
    if 'band' in fields:
        sub=['upper','band','quality','thermal','current','joint','strict','relaxed']
        rows=[]
        for (src,net),a in z.groupby(['source','net']):
            for i,name in enumerate(sub):
                ref=a[sub[i-1]] if 0<i<=5 else a.upper
                v=a[name]
                eligible=v[v<8.]
                rows.append(dict(source=src,net=net,screen=name,n=len(v),feasible=v.count(),drop=(v.isna()&ref.notna()).sum(),lower=(v<ref).sum(),ceiling=(v==8.).sum(),median=eligible.median() if len(eligible) else np.nan))
        pd.DataFrame(rows).to_csv(OUT/'attrition.csv',index=False)
        z.groupby(['source','net'])[['ref_min_A','ref_min_multiple','str_min_A','rel_min_A']].agg(['min','max']).to_csv(OUT/'fault_ranges.csv')
    u=z.query("source=='CA' and net in ['R','C']")
    legacy=pd.read_csv(HOME/'results'/'main.csv')
    j=u.merge(legacy,on=keys[1:],validate='1:1',suffixes=['','_benchmark'])
    assert len(j)==1024 and np.max(abs(j.peak-j.peak_benchmark))<1.e-8 and np.max(abs(j.vmin-j.vmin_benchmark))<1.e-8
    j=pairs.query("field=='upper' and source=='CA' and net in ['R','C']").merge(pd.read_csv(HOME/'results'/'frontier.csv'),on=['net','k'],suffixes=['','_benchmark'])
    for x in ['U0','U1','V0','V1']:assert np.allclose(j[x],j[x+'_benchmark'],equal_nan=True)
    assert (j.flip==j.fine_flip).all()
    h=np.load(HOME/'profiles'/'ausgrid.npz')
    for i,x in enumerate(['L','solar']):
        assert h[x].shape==(17520,31) and np.isfinite(h[x]).all() and h[x].min()>=0
        assert np.allclose(data('HR')[i].sum(0),.5*h[x].sum(0))
    print('Matched benchmark extrema, all original sizing decisions and Australian energy totals.')
if __name__=='__main__':analyse()
