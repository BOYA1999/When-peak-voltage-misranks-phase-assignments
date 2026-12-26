"""Paired annual runs. Each admitted rating has passed every interval."""
from engine import *
from concurrent.futures import as_completed
from itertools import product

def single(job):
    net,year,k,m=job
    out=[]; h={}
    for minute in (60,30):
        d=make(net,k,m,year,minute,1.02)
        idx=np.arange(len(d['L']))
        a=args(d)
        T=series(d,0,0.,idx)
        zero=envelope(T)
        lim=limits(d,'joint')
        for c in (0,1):
            r=dict(net=net,year=year,k=k,panel='fixed' if k<8 else 'annual',m=m,c=c,n=len(d['p']),minutes=minute,
                   ids=' '.join(map(str,d['ids'])),nt=len(idx))
            H=series(d,c,5.,idx)
            mx=envelope(H)
            for prefix,env in [('base_',zero),('',mx)]:
                for name,val in zip(metrics,env):r[prefix+name]=val
            r.update(tpeak=H[:,0].argmax(),tvuf=H[:,2].argmax(),pass5=int(not fail(mx,lim).any()),pass0=int(not fail(zero,lim).any()))
            p=np.unique(np.r_[T.argmax(0),T[:,1].argmin(),H.argmax(0),H[:,1].argmin()])
            order=np.r_[p,np.setdiff1d(idx,p,assume_unique=True)]
            top=800
            for key in ['upper','joint']:
                threshold=limits(d,key)
                if top<0:
                    r[key]=np.nan
                    continue
                step,ok,codes,checks,wit=find(*a,c,order.copy(),threshold,top)
                assert len(wit)==top-step
                r[key]=step/100. if step>=0 else np.nan
                r[key+'_checks']=checks
                if step>=0:
                    env=envelope(ok)
                    assert len(ok)==len(idx) and not fail(env,threshold).any()
                    for name,val in zip(metrics,env):r[key+'_'+name]=val
                    if key=='upper':
                        for name,v in zip(metrics,fail(env,lim)):r['viol_'+name]=int(v)
                if len(wit):
                    r[key+'_next_fail']=metrics[wit[-1,1]]
                    r[key+'_next_time']=int(wit[-1,0])
                top=step
            if minute==60:h[c]=r['joint']
            elif np.isfinite(h[c]):
                F=series(d,c,h[c],idx)
                flag=F>lim
                flag[:,1]=F[:,1]<lim[1]
                r['replay_kw']=h[c]
                r['bad_steps']=int(flag.any(1).sum())
                for name,v in zip(metrics,flag.sum(0)):r['bad_'+name]=int(v)
                for name,v in zip(metrics,envelope(F)):r['replayed_'+name]=v
                if not r['bad_steps']:assert r['joint']>=h[c]
                if h[c]==r['joint']:assert not r['bad_steps']
            out.append(r)
    return out

def run(workers=16):
    start=time.time()
    folder=OUT/'blocks';folder.mkdir(exist_ok=True)
    jobs=list(product(NETS,range(2010,2013)))
    for y in range(2010,2013):data(y,60)
    single(('R',2012,1,0))
    rng=np.random.default_rng(24)
    rng.shuffle(jobs)
    with ThreadPoolExecutor(workers) as pool:
        future={}; rows={}
        for net,y in jobs:
            file=folder/f'{net}-{y}.csv'
            if file.exists():continue
            rows[file]=[]
            for k,m in product(range(16),range(2)):future[pool.submit(single,(net,y,k,m))]=file
        for f in as_completed(future):
            file=future[f]
            rows[file].extend(f.result())
            if len(rows[file])==128:
                tab=pd.DataFrame(rows[file]).sort_values(['k','m','c','minutes'])
                tab.to_csv(file.with_suffix('.tmp'),index=False)
                file.with_suffix('.tmp').replace(file)
                print(file.name,round(time.time()-start,2),flush=True)
    tab=pd.concat([pd.read_csv(folder/f'{net}-{y}.csv') for net,y in jobs],ignore_index=True)
    assert len(tab)==6912
    tab.sort_values(['net','year','k','m','c','minutes']).to_csv(OUT/'runs.csv',index=False)
    print('Completed',round(time.time()-start,2))
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 16)
