"""Small shifts of the modelled voltage ceiling on matching high-source layouts."""
from engine import *
def run(row):
    d=make(row.net,row.k,row.m,row.year,30,1.04)
    idx=np.arange(len(d['L']))
    a=series(d,1,5.,idx)
    assert abs(a[:,0].max()-row.peak)<1e-12
    z=series(d,0,0.,idx)
    p=np.unique(np.r_[a.argmax(0),a[:,1].argmin(),z.argmax(0),z[:,1].argmin()])
    order=np.r_[p,np.setdiff1d(idx,p,assume_unique=True)]
    ans=[];top=800
    for delta in [.001,.0005,.0001,0.,-.0001,-.0005,-.001]:
        lim=limits(d,'joint');lim[0]+=delta
        if top>=0:
            step,ok,_,_,_=find(*args(d),1,order.copy(),lim,top)
            top=step
        val=top/100 if top>=0 else np.nan
        if delta==0.:assert val==row.joint
        ans.append(dict(net=row.net,k=row.k,m=row.m,year=row.year,n=row.n,delta=delta,limit=lim[0],joint=val,peak=row.peak,clean=not fail(envelope(z),lim).any()))
    return ans
def main(workers):
    z=pd.read_csv(OUT/'tap_probes.csv').query('tap==1.04 and test==5')
    jobs=list(z.itertuples(index=False));run(jobs[0])
    with ThreadPoolExecutor(workers) as pool:rows=[r for group in pool.map(run,jobs) for r in group]
    df=pd.DataFrame(rows);df.to_csv(OUT/'tolerance.csv',index=False)
    summ=[]
    for delta,g in df.groupby('delta'):
        p=g.set_index(['net','year','k','n','m']).unstack('m')
        gap=(p.joint[1]-p.joint[0]).round(2)
        d=p.peak[0]-p.peak[1]
        u=np.where(abs(d)<1e-8,0,np.sign(d))
        loss=((abs(gap)-u*gap)/2*p.index.get_level_values('n')).round(4)
        loss[p.joint.max(1)==8]=np.nan
        summ.append(dict(delta=delta,resolved=loss.count(),wrong=(loss>0).sum(),mean=loss.mean(),maximum=loss.max()))
    t=pd.DataFrame(summ);t.to_csv(OUT/'tolerance_summary.csv',index=False)
    print(t)
if __name__=='__main__':main(16)
