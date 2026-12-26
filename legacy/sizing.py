"""Annual upper-voltage-only PV screen. No monotonicity assumed within grid."""
from run import *
def sweep(job):
    net,k,m,c=job
    ld,s=profiles()
    daytime=np.flatnonzero(s.max(1)>0)
    dark=np.flatnonzero(s.max(1)==0)
    night=abs(simulate(net,k,m,0,cap=0.,idx=dark)['v'])
    nh,nl=night.max(),night.min()
    sub=ld[daytime],s[daytime]
    rows=[]
    for a in range(81):
        size=a/10.
        d=simulate(net,k,m,c,cap=size,data=sub)
        v=abs(d['v'])
        rows.append((net,k,m,c,size,max(nh,v.max()),min(nl,v.min()),d['it']))
    return rows
if __name__=='__main__':
    profiles()
    simulate('R',0)
    with ThreadPoolExecutor(workers) as pool:
        t=time.time()
        for n in 'RC':
            for block in range(4):
                rows=[r for rs in pool.map(sweep,[(n,k,m,c) for k in range(32*block,32*(block+1))
                                     for m in range(2) for c in range(2)]) for r in rs]
                pd.DataFrame(rows,columns=['net','k','m','c','size','peak','vmin','iterations']).to_csv(
                    res/'sweep.csv',mode='w' if n=='R' and block==0 else 'a',index=False,header=n=='R' and block==0)
                print(n,block,len(rows),round(time.time()-t,1),flush=True)
