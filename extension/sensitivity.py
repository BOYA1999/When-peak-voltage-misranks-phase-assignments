"""54 full-factorial settings on all layouts. Partial ordering prunes redundant tests."""
from engine import *
from itertools import product
from concurrent.futures import as_completed
KS=tuple(range(16))
SETS=list(product([7.5,5.,4.],[4.,3.,2.],[63.,50.]))
def solve(job):
    net,y,k,m,tap=job
    d=make(net,k,m,y,30,tap)
    idx=np.arange(len(d['L']));n=len(d['p'])
    zero=series(d,0,0.,idx)
    dark=np.all(d['solar']==0,axis=1)
    darkmax=envelope(zero[dark]);b=envelope(zero)
    out=[]
    for c in [0,1]:
        H=series(d,c,5.,idx)
        mx=envelope(H)
        p=np.unique(np.r_[zero.argmax(0),zero[:,1].argmin(),H.argmax(0),H[:,1].argmin()])
        order=np.r_[p,np.setdiff1d(idx,p,assume_unique=True)]
        cache=[]
        for T,X,I in SETS:
            lim=np.array([1.05,.95,.02,T*n,T*n*1000/(3*d['base']),X*n,I])
            top=800; env=None; method='search'
            if fail(darkmax,lim).any():top=-1;method='zero generation'
            else:
                for large,endpoint,last in cache:
                    if np.all(large>=lim) and endpoint<top:
                        top=endpoint;env=last
                if top<0:method='empty superset'
                elif env is not None and not fail(env,lim).any():method='passing superset endpoint'
            if method=='search':
                step,a,_,_,w=find(*args(d),c,order.copy(),lim,top)
                assert len(w)==top-step
                env=envelope(a) if step>=0 else None
                if step>=0:assert len(a)==len(idx) and not fail(env,lim).any()
            else:step=top
            cache.append((lim,step,env))
            r=dict(net=net,year=y,k=k,m=m,c=c,n=n,tap=tap,T=T,X=X,I=I,peak=mx[0],pass0=int(not fail(b,lim).any()),
                   pass5=int(not fail(mx,lim).any()),joint=step/100 if step>=0 else np.nan,shortcut=method)
            out.append(r)
    return out
def run(workers):
    start=time.time()
    folder=OUT/'factorial_all';folder.mkdir(exist_ok=True)
    jobs=list(product(NETS,range(2010,2013)))
    np.random.default_rng(19).shuffle(jobs)
    for y in range(2010,2013):data(y,30)
    solve(('R',2011,1,0,1.02))
    with ThreadPoolExecutor(workers) as pool:
        task={};rows={}
        for net,y in jobs:
            file=folder/f'{net}-{y}.csv'
            if file.exists():continue
            rows[file]=[]
            done=set()
            for k,m,t in product(sorted(set(KS)-done),(0,1),(1.0,1.02,1.04)):
                task[pool.submit(solve,(net,y,k,m,t))]=file
        for f in as_completed(task):
            file=task[f]
            rows[file].extend(f.result())
            if len(rows[file])==len(KS)*2*3*36:
                tab=pd.DataFrame(rows[file]).sort_values(['k','m','c','tap','T','X','I'])
                tab.to_csv(file.with_suffix('.tmp'),index=False)
                file.with_suffix('.tmp').replace(file)
                print(file.name,round(time.time()-start,2),flush=True)
    allrows=pd.concat([pd.read_csv(folder/f'{net}-{y}.csv') for net,y in jobs],ignore_index=True)
    assert len(allrows)==186624
    allrows.sort_values(['net','year','k','m','c','tap','T','X','I']).to_csv(OUT/'factorial.csv',index=False)
    print('Completed',round(time.time()-start,2))
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 16)
