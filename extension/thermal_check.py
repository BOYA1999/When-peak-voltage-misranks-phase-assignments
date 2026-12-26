"""Conductor-current check on R and C for the reference tap.

Run python extension/thermal_check.py [workers] after both sets of simulations.
Optional second argument AU or CA limits the replay to that source.
This calculation does not change the candidate limits. No line limits are
inferred for the ENWL circuits. Compare currents with the model
references on each branch (same reference for phases and neutral).
"""
from engine import OUT, make, data, old, metrics, feeder
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from importlib.util import spec_from_file_location,module_from_spec
from numba import njit
import numpy as np
import pandas as pd
import sys

@njit(nogil=True)
def sweep(L,S,b,p,x,c,tap,base,parent,Z):
    # Source-grounded neutral only. Explicitly sum the four conductor currents
    # at all branches and propagate conductor potentials in volts.
    nbus=len(parent)
    assert parent[0]==-1
    for j in range(1,nbus):
        assert 0<=parent[j]<j
    source=np.zeros(4,np.complex128)
    for h in range(3):
        source[h]=tap*base*np.exp(-2j*np.pi*h/3)
    w=np.exp(2j*np.pi/3)
    pf=np.tan(np.arccos(.97))
    curr=np.empty((nbus,4),np.complex128)
    v=np.empty_like(curr)
    u=np.empty(len(p),np.complex128)
    peaks=np.zeros((nbus,4))
    timestamps=np.zeros((nbus,4),np.int64)
    peak=0.
    low=1e6
    vuf=kva=phaseA=serviceA=0.
    export=-1.e9
    retries=0
    maxsteps=0
    for t in range(len(L)):
        for retry in range(3):
            relax=(.72 if c else 1.) if retry==0 else (.32 if retry==1 else .12)
            for i in range(len(p)):
                u[i]=source[p[i]]
            for step in range(1,401):
                curr[:,:]=0j
                service=0.
                for i in range(len(p)):
                    gen=S[t,i]*x
                    q=0.
                    if c and gen>.05*x:
                        q=min(np.sqrt(max((1.1*x)**2-gen*gen,0.)),
                              .44*1.1*x*max(0.,min(1.,(abs(u[i])/base-1.02)/.06)))
                    a=(1000*(L[t,i]-gen+1j*(pf*L[t,i]+q))/u[i]).conjugate()
                    curr[b[i],p[i]]+=a
                    curr[b[i],3]-=a
                    service=max(service,abs(a))
                for j in range(nbus-1,0,-1):
                    for h in range(4):
                        curr[parent[j],h]+=curr[j,h]
                for h in range(4):
                    v[0,h]=source[h]
                for j in range(1,nbus):
                    for h in range(4):
                        y=v[parent[j],h]
                        for g in range(4):
                            y-=Z[j,h,g]*curr[j,g]
                        v[j,h]=y
                error=0.
                for i in range(len(p)):
                    diff=v[b[i],p[i]]-v[b[i],3]-u[i]
                    error=max(error,abs(diff))
                    u[i]+=relax*diff
                if error<1.e-11*base:
                    break
            if error<1.e-11*base:
                break
        if not error<1.e-11*base:raise ValueError('ABCN sweep failed')
        retries+=int(retry>0)
        maxsteps=max(maxsteps,step)
        for i in range(len(p)):
            j=b[i]
            mag=abs(v[j,p[i]]-v[j,3])/base
            peak=max(peak,mag)
            low=min(low,mag)
            pos=v[j,0]+w*v[j,1]+w*w*v[j,2]
            neg=v[j,0]+w*w*v[j,1]+w*v[j,2]
            vuf=max(vuf,abs(neg)/abs(pos))
        power=0j
        for h in range(3):
            power+=source[h]*curr[0,h].conjugate()/1000
            phaseA=max(phaseA,abs(curr[0,h]))
        kva=max(kva,abs(power))
        export=max(export,-power.real)
        serviceA=max(serviceA,service)
        for j in range(1,nbus):
            for h in range(4):
                a=abs(curr[j,h])
                if a>peaks[j,h]:
                    peaks[j,h]=a
                    timestamps[j,h]=t
    return peaks[1:],timestamps[1:],np.array([peak,low,vuf,kva,phaseA,export,serviceA]),maxsteps,retries

LEGACY=OUT.parents[1]/'legacy'

@lru_cache(None)
def ca_data():
    # Import under a separate name. The California reader checks all 17 hashes.
    spec=spec_from_file_location('thermal_legacy_model',LEGACY/'model.py')
    impl=module_from_spec(spec)
    spec.loader.exec_module(impl)
    assert impl.codes==old.codes
    ld,sun=impl.profiles()
    assert ld.shape==sun.shape==(8760,17)
    assignments=pd.read_csv(LEGACY/'results'/'assignments.csv')
    maps={}
    for net in ['C','R']:
        f=pd.read_csv(LEGACY/'results'/'external'/f'CA_{net}.map.csv')
        for k,tab in f.groupby('k'):
            b,p=old.design(net,k)
            tab=tab.sort_values('service')
            a=assignments[(assignments.net==net)&(assignments.k==k)].sort_values('profile')
            for ids in (a.profile,tab.service,tab.profile_id):
                np.testing.assert_array_equal(ids,np.arange(1,18))
            np.testing.assert_array_equal(a.bus,b)
            np.testing.assert_array_equal(tab.compact_bus,b-1)
            for m in [0,1]:
                phase=p if not m else (-p)%3
                np.testing.assert_array_equal(a['phase'+str(m)],phase)
                np.testing.assert_array_equal(tab['phase'+str(m)],phase)
                maps[(net,k,m)]=(b-1,phase)
    assert len(maps)==512
    return ld,sun,maps

def check(row):
    au=hasattr(row,'year')
    if au:
        d=make(row.net,row.k,row.m,row.year,30,1.02)
        assert row.minutes==30 and ' '.join(map(str,d['ids']))==row.ids
    else:
        assert row.source=='CA'
        ld,sun,maps=ca_data()
        b,p=maps[(row.net,row.k,row.m)]
        parent,Z,base=feeder(row.net)[:3]
        d=dict(L=ld,solar=sun,b=b,p=p,source=1.02,base=base,parent=parent,Z=Z)
    assert row.nt==len(d['L']) and row.n==17
    sections=old.sections(row.net)
    assert all(j==r+2 and i==d['parent'][j-1]+1 for r,(i,j,_,_) in enumerate(sections))
    ratings=np.array([old.codes[code][-1] for i,j,length,code in sections])
    results=[];cache={}
    # The same no-PV state serves both control modes. For coincident endpoints
    # reuse the physical sweep only within one plan and mode.
    todo=(['base'] if row.c==0 else [])+['upper','joint']
    for screen in todo:
        x=0. if screen=='base' else getattr(row,screen)
        if np.isnan(x):continue
        if x not in cache:
            cache[x]=sweep(d['L'],d['solar'],d['b'],d['p'],x,row.c,
                           d['source'],d['base'],d['parent'],d['Z'])
        amps,times,values,maxsteps,retries=cache[x]
        expected=np.array([getattr(row,screen+'_'+q) for q in metrics])
        delta=np.abs(values-expected)
        assert np.isfinite(amps).all() and (delta < [1e-9,1e-9,1e-9,1e-6,1e-6,1e-6,1e-6]).all(),(row.net,screen,x,delta)
        rec=dict(net=row.net,k=row.k,m=row.m,c=row.c,screen=screen,
                 kW_per_service=x,steps=row.nt,pass0=row.pass0 if au else int(row.joint_pass0),
                 sweep_max_it=maxsteps,retried_intervals=retries)
        if au:rec['year']=row.year
        rec.update({'abs_err_'+q:z for q,z in zip(metrics,delta)})
        frac=amps/ratings[:,None]
        for name,start,stop in [('phase',0,3),('neutral',3,4)]:
            view=frac[:,start:stop]
            r,h=np.unravel_index(view.argmax(),view.shape)
            h+=start
            i,j,_,code=sections[r]
            rec.update({name+'_'+q:z for q,z in
                        dict(loading=frac[r,h],amps=amps[r,h],rating_A=ratings[r],
                             upstream=i,downstream=j,wire='ABCN'[h],line=code,t=times[r,h]).items()})
        rec['any_excess']=bool(frac.max()>1.)
        results.append(rec)
    return results

def run(workers=6,source='AU'):
    print(source,flush=True)
    if source=='AU':
        raw=pd.read_csv(OUT/'resolution.csv',low_memory=False)
        keys=['net','year','k','m','c']
        f=raw.loc[raw.net.isin(['R','C'])].sort_values(keys)
        assert len(f)==384
        for y in [2010,2011,2012]:data(y,30)
        prefix='thermal_'
    else:
        keys=['net','k','m','c']
        f=pd.concat([pd.read_csv(LEGACY/'results'/'external'/f'CA_{net}.csv') for net in ['R','C']]).sort_values(keys)
        assert len(f)==1024
        ca_data()
        prefix='thermal_ca_'
    assert not f.duplicated(keys).any()
    assert (f[['upper','joint']].max()<8).all()
    jobs=list(f.itertuples(index=False))
    rows=check(jobs[0])
    with ThreadPoolExecutor(workers) as pool:
        for i,tab in enumerate(pool.map(check,jobs[1:]),2):
            rows.extend(tab)
            if i%64==0:print('Processed',i,'of',len(jobs),flush=True)
    v=pd.DataFrame(rows)
    for key in ['upper','joint']:
        assert (v.screen==key).sum()==f[key].count()
    assert (v.screen=='base').sum()==len(f)//2
    v.to_csv(OUT/(prefix+'endpoints.csv'),index=False)
    g=v.groupby(['net','screen']).agg(n=('k','size'),max_phase=('phase_loading','max'),
            max_neutral=('neutral_loading','max'),over_reference=('any_excess','sum'),
            maximum_iterations=('sweep_max_it','max'),retries=('retried_intervals','sum'))
    g=g.reindex(pd.MultiIndex.from_product([['C','R'],['base','upper','joint']],names=['net','screen']))
    g['n']=g.n.fillna(0).astype(int)
    g.to_csv(OUT/(prefix+'summary.csv'))
    print(g.to_string())
    print(v.filter(regex='^abs_err_').max())
    print('Distinct solves',v.drop_duplicates(keys+['kW_per_service']).steps.sum())
    endpoints=v[v.screen!='base']
    if source=='CA':
        ref=pd.read_csv(LEGACY/'results'/'endpoints.csv')
        chk=ref.merge(v[v.screen=='upper'],on=keys,validate='1:1')
        assert len(chk)==len(ref)==v.screen.eq('upper').sum()
        np.testing.assert_allclose(chk['size'],chk.kW_per_service,rtol=0,atol=1e-12)
        np.testing.assert_allclose(chk.loading,np.maximum(chk.phase_loading,chk.neutral_loading),rtol=0,atol=1e-8)
        print('Verified CA upper maxima against separate line paths:',len(chk))
        return
    print('Endpoint excess count:',endpoints.any_excess.sum())

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    for source in sys.argv[2:] or ['AU','CA']:
        if source not in ['AU','CA']:raise SystemExit('Expected AU or CA')
        run(int(sys.argv[1]) if len(sys.argv)>1 else 6,source)
