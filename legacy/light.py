"""Commercial topology, half native demand, unchanged PV. Test for background voltage stress."""
from run import *
def job(key):
    k,m,c=key
    ld,ss=profiles()
    inputs=(ld*.5,ss)
    night=abs(simulate('C',k,m,0,cap=0.,idx=dark,data=inputs)['v'])
    nh,nl=night.max(),night.min()
    sub=ld[day]*.5,ss[day]
    rows=[]
    def record(size,stage):
        v=abs(simulate('C',k,m,c,cap=size,data=sub)['v'])
        rows.append([k,m,c,size,max(nh,v.max()),min(nl,v.min()),stage])
    for j in range(81):
        record(j/10.,0)
    good=[r[3] for r in rows if r[4]<=1.05]
    if good and max(good)<8:
        for j in range(1,10):record(round(max(good)+j*.01,2),1)
    return rows
if __name__=='__main__':
    ld,s=profiles()
    day=np.flatnonzero(s.max(1)>0)
    dark=np.flatnonzero(s.max(1)==0)
    simulate('R',0)
    with ThreadPoolExecutor(workers) as pool:
        data=[r for rs in pool.map(job,[(k,m,c) for k in range(128) for m in range(2) for c in range(2)]) for r in rs]
    pd.DataFrame(data,columns=['k','m','c','size','peak','vmin','stage']).to_csv(res/'light.csv',index=False)
