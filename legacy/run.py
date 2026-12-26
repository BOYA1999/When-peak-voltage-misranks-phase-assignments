"""Run annual paired experiments. Launch from this directory."""
import os
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[var]='1'
from concurrent.futures import ThreadPoolExecutor
from model import *
import time
workers=min(8,os.cpu_count() or 1)
res=HOME/'results'
res.mkdir(exist_ok=True)
settings={'main':{},'3kW':dict(cap=3.),'7kW':dict(cap=7.),'soft':dict(width=.12),
          'late':dict(knee=1.04),'S1':dict(size=1.),'PF1':dict(pf=1.),
          'sym':dict(variant='sym'),'diag':dict(variant='diag'),'trafo':dict(variant='trafo'),
          'earth':dict(variant='earth'),'tap1':dict(source=1.),
          'pureR':dict(variant='pureR',pf=1.),'common':{}}
train=(np.arange(8760)//(24*7))%2==0
def calc(job):
    net,k,name=job
    kw=settings[name].copy()
    ld,sol=profiles()
    if name=='common':
        sol=np.repeat(sol.mean(axis=1)[:,None],17,axis=1)
        kw['data']=(ld,sol)
    rows=[]
    for m in range(2):
        b,p,z=connection(net,k,m,kw.get('variant','full'))
        for c in (0,1):
            a=simulate(net,k,m,c,**kw)
            v=np.abs(a['v'])
            high=v.max(1)
            peak=high.argmax()
            r=dict(net=net,k=k,setting=name,m=m,c=c,peak=high[peak],h=int(peak),site=b[v[peak].argmax()],
                phase=p[v[peak].argmax()],vmin=v.min(),loss=a['loss'].sum(),q=a['q'].sum(),
                hours=(high>1.05).sum(),custhours=(v>1.05).sum(),homes=(v.max(0)>1.05).sum(),
                area=np.maximum(high-1.05,0).sum(),hours06=(high>1.06).sum(),hours07=(high>1.07).sum(),
                low=(v.min(1)<.95).sum(),it=a['it'])
            if name=='main':
                for sub,ix in [('train',train),('test',~train),('early',np.arange(8760)<4380),('late',np.arange(8760)>=4380)]:
                    r[sub]=high[ix].max()
                    r[sub+'hours']=(high[ix]>1.05).sum()
                r['p999']=np.quantile(high,.999)
                j=((ld-5*sol+1j*(ld*np.tan(np.arccos(.97))+a['q']))/a['v']).conj()*(1000/BASE)
                # Track the largest branch utilization (any conductor) and neutral current.
                paths1=paths(net)[b]
                amp=np.array([codes[x[-1]][-1] for x in sections(net)])
                ne=np.abs(j@paths1)
                r['neutral']=ne.max()
                r['loading']=max((ne/amp).max(),max((np.abs(j[:,p==ph]@paths1[p==ph])/amp).max() for ph in range(3)))
                if c==0:u=high.copy()
                else:
                    r['worseh']=np.sum(high>u+.0001)
                    r['newh']=np.sum((high>1.05)&(u<=1.05))
                    r['curedh']=np.sum((high<=1.05)&(u>1.05))
                    r['worstincrease']=(high-u).max()
            rows.append(r)
    return rows
if __name__=='__main__':
    import sys
    profiles()
    simulate('R',0)
    with ThreadPoolExecutor(workers) as pool:
        for name in (sys.argv[1:] or list(settings)):
            t=time.time()
            count=128 if name=='main' else 64
            rows=[r for rs in pool.map(calc,[(n,k,name) for n in 'RC' for k in range(count)]) for r in rs]
            pd.DataFrame(rows).to_csv(res/(name+'.csv'),index=False)
            print(name,len(rows),'rows',round(time.time()-t,1),'seconds',flush=True)
    pd.DataFrame([(net,k,h+1,b,p,(-p)%3) for net in 'RC' for k in range(128)
                   for h,(b,p) in enumerate(zip(*design(net,k)))],
                 columns=['net','k','profile','bus','phase0','phase1']).to_csv(res/'assignments.csv',index=False)
