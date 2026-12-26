"""Matched influence tests. Change a service limit or one profile, never both."""
from external import *
from summarise_external import paired
@lru_cache(None)
def replacement(key):
    with np.load(HOME/'profiles'/'replacement.npz') as a:
        u=a[key]
        return u,u.reshape(-1,2).mean(1)
# Identify the largest half-hour load within the locally restored pilot.
with np.load(HOME/'profiles'/'ausgrid.npz') as pilot:
    peak_index=int(pilot['L'].max(axis=0).argmax())
def check(job):
    row=job
    src,net,k,m,c=[row[t] for t in ('source','net','k','m','c')]
    d=make(net,k,m,src)
    chosen=d['ids']==peak_index
    out=dict(source=src,net=net,k=k,m=m,c=c,uses_peak=chosen.any(),joint=row['joint'],joint_pass0=row['joint_pass0'])
    for name in ('service63','swap_profile'):
        if (name=='swap_profile' and not chosen.any()) or (name=='service63' and max(row['base_service_A'],row['service_A'],row.get('upper_service_A',0))<50 and not np.isnan(row['joint']) and row['joint']==row['upper']):
            out[name]=row['joint']
            continue
        lim=limits(d,'joint')
        if name=='service63':
            lim[-1]=63.
            if np.isnan(row['upper']):
                out[name]=np.nan
                continue
            top=int(round(row['upper']*100))
        else:
            assert chosen.sum()==1
            for typ in ['L','solar']:
                d[typ]=d[typ].copy()
                d[typ][:,chosen]=replacement(typ)[int(src=='HR')][:,None]
            top=800
        first=np.unique([row['tpeak'],row['tvuf'],d['L'].max(1).argmax(),d['L'].sum(1).argmax(),d['solar'].sum(1).argmax()]).astype(int)
        ix=np.r_[first,np.setdiff1d(np.arange(len(d['L'])),first)]
        step,a,_,_,_=find(*args(d),c,ix,lim,top)
        if step>=0:assert len(a)==len(ix) and not fail(envelope(a),lim).any()
        out[name]=step/100 if step>=0 else np.nan
    return out
if __name__=='__main__':
    rows=[]
    for src in ['AU','HR']:
        for n in NETS:
            f=pd.read_csv(OUT/f'{src}_{n}.csv')
            with ThreadPoolExecutor(12) as pool:
                rows.extend(list(pool.map(check,f.to_dict('records'))))
            print(src,n,flush=True)
    f=pd.DataFrame(rows)
    f['n']=f.net.map({net:len(make(net,0,0)['b']) for net in NETS})
    assert (f.service63.fillna(-1)>=f.joint.fillna(-1)).all()
    f.to_csv(OUT/'influence.csv',index=False)
    match=f[f.source=='HR'].merge(f[f.source=='AU'],on=['net','k','m','c','uses_peak'],suffixes=['_hr','_au'],validate='1:1')
    t=[]
    for mode in ['joint','service63','swap_profile']:
        a=match[mode+'_au']; h=match[mode+'_hr']
        print(mode,'HR',h.count(),'AU',a.count(),'HR only',(h.notna()&a.isna()).sum(),'AU only',(h.isna()&a.notna()).sum(),'HR only including the peak-demand profile',(h.notna()&a.isna()&match.uses_peak).sum())
        for s in ['AU','HR']:
            g=paired(f[f.source==s],mode)
            t.append(g.drop(columns=['baseline','passflip','passpair']))
    pd.concat(t).to_csv(OUT/'influence_pairs.csv',index=False)
