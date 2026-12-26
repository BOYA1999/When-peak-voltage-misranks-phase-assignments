"""Local resolution check on the last accepted coarse interval; preserve empty sets."""
from run import *
def compute(job):
    net,k,m,c,base=job
    ld,s=profiles()
    lday=ld[day]
    sday=s[day]
    night=abs(simulate(net,k,m,0,cap=0.,idx=dark)['v'])
    nh,nl=night.max(),night.min()
    b,p,_=connection(net,k,m)
    amp=np.array([codes[x[-1]][-1] for x in sections(net)])
    path=paths(net)[b]
    rows=[]
    for inc in range(10):
        size=round(base+inc*.01,2)
        d=simulate(net,k,m,c,cap=size,data=(lday,sday))
        v=abs(d['v'])
        rows.append([net,k,m,c,size,max(nh,v.max()),min(nl,v.min())])
    return rows
if __name__=='__main__':
    ld,s=profiles()
    day=np.flatnonzero(s.max(1)>0)
    dark=np.flatnonzero(s.max(1)==0)
    simulate('R',0)
    f=pd.read_csv(res/'sweep.csv')
    coarse=f[f.peak<=1.05].groupby(['net','k','m','c'])['size'].max()
    assert coarse.max()<8.
    with ThreadPoolExecutor(workers) as pool:
        rows=[r for rs in pool.map(compute,[(*ix,base) for ix,base in coarse.items()]) for r in rs]
    pd.DataFrame(rows,columns=['net','k','m','c','size','peak','vmin']).to_csv(res/'fine.csv',index=False)
