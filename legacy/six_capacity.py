"""Enumerate six whole-group assignments on both California circuits.

Usage: python six_capacity.py [workers]. Use --check for an arithmetic check
of the locally generated summaries without resimulating. Existing CA_R.csv, CA_C.csv and
frontier.csv are used as reference checks only. In the lexicographic order
ABC, ACB, BAC, BCA, CAB, CBA, the first two assignments match the original pair.
"""
import os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, combinations
from time import perf_counter
import tempfile
sys.dont_write_bytecode=True
HOME=Path(__file__).resolve().parent
OUT=HOME/'results'
if __name__=='__main__':
    _temp=tempfile.TemporaryDirectory(prefix='six_jit_',dir=OUT)
    os.environ['NUMBA_CACHE_DIR']=_temp.name
import external as ext
from external import old, np, pd
labels=tuple(''.join(p) for p in permutations('ABC'))
orders=tuple(np.array(p,dtype=np.int64) for p in permutations(range(3)))
screens=('upper','joint')

def design(net,k,m):
    parent,Z,base,_,_,path,Ze=ext.feeder(net)
    b,p=old.design(net,k)
    b=b-1
    p=orders[m][p]
    L,S=ext.data('CA')
    vbus,ix=np.unique(b,return_inverse=True)
    shared=np.einsum('ib,jb,bkl->ikjl',path[vbus],path[b],Ze,optimize=True)
    zz=shared[:,:,np.arange(len(p)),p]*1000/base**2
    z=np.ascontiguousarray(zz[ix,p,:])
    z1=np.ascontiguousarray(np.einsum('i,bih->bh',old.UNIT.conj()/3,zz))
    z2=np.ascontiguousarray(np.einsum('i,bih->bh',old.UNIT/3,zz))
    q=3*(b-1)+p
    np.testing.assert_allclose(z,old.busZ(net,'full')[np.ix_(q,q)]*1000/base**2,rtol=0,atol=1e-16)
    return dict(net=net,k=k,m=m,source='CA',base=base,parent=parent,Z=Z,b=b,p=p,L=L,
                solar=S,z=z,z1=z1,z2=z2,e=1.02*old.UNIT[p])

def solve(job):
    net,k,m=job
    d=design(*job)
    a=ext.args(d)
    idx=np.arange(len(d['L']))
    baseline=ext.series(d,0,0.,idx)
    base=ext.envelope(baseline)
    rows=[]
    for c in (0,1):
        h=ext.series(d,c,5.,idx)
        row=dict(net=net,k=k,m=m,assignment=labels[m],c=c,peak5=h[:,0].max())
        priority=np.unique(np.r_[h.argmax(0),h[:,1].argmin(),baseline.argmax(0),baseline[:,1].argmin()])
        order=np.r_[priority,np.setdiff1d(idx,priority)]
        top=800
        for screen in screens:
            lim=ext.limits(d,screen)
            row[screen+'_pass0']=not ext.fail(base,lim).any()
            step=-1
            if top>=0:
                step,ok,codes,checks,w=ext.find(*a,c,order.copy(),lim,top)
                assert len(w)==top-step==codes.sum()
                row[screen+'_interval_checks']=checks
                if step>=0:
                    assert len(ok)==len(idx) and not ext.fail(ext.envelope(ok),lim).any()
                    row[screen+'_maxpu']=ok[:,0].max()
            row[screen]=step/100 if step>=0 else np.nan
            if step<800:
                # Verify a violating interval at the next grid point (or zero for an empty set).
                pos=0 if step<0 else step+1
                above=row.get('upper_next_index') if step==top or top<0 else int(w[-1,0])
                test=ext.series(d,c,pos/100.,np.array([above]))[0]
                assert ext.fail(test,lim).any()
                row[screen+'_next_index']=above
            top=step
        rows.append(row)
    return rows

def compute(workers):
    start=perf_counter()
    jobs=[(net,k,m) for net in ['R','C'] for k in range(128) for m in range(6)]
    old.profiles()
    for net in 'RC':
        ext.feeder(net)
        old.busZ(net,'full')
    rows=solve(jobs[0])
    print('First permutation done',round(perf_counter()-start,2),flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for i,block in enumerate(pool.map(solve,jobs[1:]),start=2):
            rows.extend(block)
            if i%96==0:print(i,'of',len(jobs),round(perf_counter()-start,2),'s',flush=True)
    tab=pd.DataFrame(rows)
    assert len(tab)==3072
    tab.to_csv(OUT/'six_capacity.csv',index=False)
    return tab

def summarize(t,check=False):
    assert len(t)==3072 and set(t.net)=={'R','C'} and set(t.k)==set(range(128))
    assert set(t.c)=={0,1} and set(t.m)==set(range(6))
    assert (t.assignment==t.m.map(dict(enumerate(labels)))).all()
    assert not t.duplicated(['net','k','m','c']).any()
    for name in screens:
        assert t[name].dropna().between(0,8).all()
        assert t[name+'_maxpu'].notna().equals(t[name].notna())
        assert t[name+'_maxpu'].dropna().le(1.05).all()
        assert t[name+'_next_index'].notna().equals(t[name].ne(8))
    assert (t.joint.fillna(-1)<=t.upper.fillna(-1)).all()
    # Check every original two-plan endpoint under both screens, including empty sets.
    keys=['net','k','m','c']
    ref=pd.concat([pd.read_csv(OUT/'external'/f'CA_{net}.csv') for net in 'RC'])
    a=t[t.m<2].set_index(keys).sort_index()
    b=ref.set_index(keys).sort_index()
    assert len(a)==len(b)==1024 and a.index.equals(b.index)
    np.testing.assert_allclose(a.peak5,b.peak,rtol=0,atol=1e-10)
    for name in screens:
        np.testing.assert_allclose(a[name],b[name],rtol=0,atol=0,equal_nan=True)
    # The upper-only sweep is also compared with the original refined endpoints.
    f=pd.read_csv(OUT/'frontier.csv').set_index(['net','k']).sort_index()
    for (m,c),g in a.groupby(level=['m','c']):
        np.testing.assert_allclose(g.upper,f['UV'[c]+str(m)],rtol=0,atol=0,equal_nan=True)
    print('Verified all overlapping plan-mode results for both screens.')
    pairs=[]; layouts=[]
    for (net,k),g in t.groupby(['net','k']):
        assert len(g)==12
        for name in screens:
            # Integer grid indices avoid floating point artifacts in ties.
            arr=g.pivot(index='m',columns='c',values=name).reindex(index=range(6),columns=[0,1])
            steps=np.rint(arr.values*100)
            assert np.allclose(steps/100,arr.values,equal_nan=True)
            allowed=np.isfinite(steps)&(steps<800)
            valid=allowed.all(axis=1)
            passed0=g.groupby('m')[name+'_pass0'].all().reindex(range(6)).values
            r=dict(net=net,k=k,screen=name,complete=valid.all(),valid_plans=valid.sum(),
                   pass0_all=passed0.all(),empty=np.isnan(steps).sum(),ceiling=(steps==800).sum())
            flips=ties=large=clean=0
            for i,j in combinations(range(6),2):
                if not (valid[i] and valid[j]): continue
                du,dv=steps[i]-steps[j]
                flip=du*dv<0
                tie=du*dv==0
                material=flip and min(abs(du),abs(dv))>=10
                clean_ij=passed0[i] and passed0[j]
                flips+=int(flip); ties+=int(tie);large+=int(material);clean+=int(flip and clean_ij)
                pairs.append(dict(net=net,k=k,screen=name,i=i,j=j,du=du/100,dv=dv/100,pass0=clean_ij,
                                  complete=valid.all(),tied=tie,flip=flip,both_gaps_ge_010=material))
            r.update(flips=flips,ties=ties,large=large,flips_clean=clean)
            if valid.all():
                U,V=steps.T
                u=np.flatnonzero(U==max(U))
                v=np.flatnonzero(V==max(V))
                both=np.intersect1d(u,v)
                r.update(best_U='|'.join(labels[j] for j in u),best_V='|'.join(labels[j] for j in v),
                         unique=len(u)==len(v)==1,disjoint=len(both)==0,same_set=np.array_equal(u,v),
                         regret_kW=round(float((max(V)-V[u].mean())*17/100),6))
                if not len(both):assert flips>0
            layouts.append(r)
    l=pd.DataFrame(layouts)
    d=pd.DataFrame(pairs)
    assert len(l)==512 and len(d)<=7680
    summary=[]
    for name in screens:
        for net in ['R','C','RC']:
            base=l[(l.screen==name)&l.net.isin(list(net))]
            z=base[base.complete]
            d0=d[(d.screen==name)&d.net.isin(list(net))]
            pair=d0[d0.complete]
            assert len(pair)==len(z)*15
            summary.append(dict(screen=name,net=net,layouts=len(base),complete=len(z),
                  empty=base['empty'].sum(),ceiling=base.ceiling.sum(),
                  all_valid_pairs=len(d0),all_pair_ties=d0.tied.sum(),all_pair_flips=d0.flip.sum(),
                  original_valid=len(d0[(d0.i==0)&(d0.j==1)]),
                  original_reversals=d0[(d0.i==0)&(d0.j==1)].flip.sum(),
                  complete_pairs=len(pair),pair_ties=pair.tied.sum(),pair_flips=pair.flip.sum(),
                  both_gaps_ge_010=pair.both_gaps_ge_010.sum(),any_reversal=(z.flips>0).sum(),
                  any_large=(z.large>0).sum(),unique_both=z.unique.sum(),
                  unique_changed=(z.unique & z.disjoint).sum(),no_shared_best=z.disjoint.sum(),
                  identical_best_set=z.same_set.sum(),mean_regret_kW=z.regret_kW.mean(),
                  pass0_all=z.pass0_all.sum(),pass0_no_shared=z[z.pass0_all].disjoint.sum(),
                  pass0_flips=z[z.pass0_all].flips.sum()))
    s=pd.DataFrame(summary)
    assert list(s.loc[s.net=='RC','original_valid'])[0]==int(f.complete.sum())
    assert list(s.loc[s.net=='RC','original_reversals'])[0]==int(f.fine_flip.sum())
    for title,obj in [('pairs',d),('layouts',l),('summary',s)]:
        path=OUT/f'six_{title}.csv'
        if check:
            pd.testing.assert_frame_equal(obj,pd.read_csv(path),check_dtype=False,rtol=0,atol=1e-10)
        else:
            obj.to_csv(path,index=False)
    print(s.to_string(index=False))

if __name__=='__main__':
    if not __debug__:raise SystemExit('Keep Python assertions enabled.')
    if sys.argv[1:]==['--check']:
        result=pd.read_csv(OUT/'six_capacity.csv')
    else:
        result=compute(int(sys.argv[1]) if len(sys.argv)>1 else 10)
    summarize(result,check=sys.argv[1:]==['--check'])
