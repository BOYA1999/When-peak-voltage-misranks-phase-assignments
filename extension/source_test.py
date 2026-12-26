"""Sensitivity to the test rating within the same layouts. Numerical checks at all costly high-source choices."""
from engine import *
from independent import original_buses,snapshot,LIMITS
def test(tup):
    net,y,k,m,tap,expected,peak=tup
    d=make(net,k,m,y,30,tap)
    lim=limits(d,'joint')
    idx=np.arange(len(d['L']))
    rows=[]
    for x in (.25,.5,1.,2.,3.,4.,5.):
        a=series(d,1,x,idx);env=envelope(a)
        if x==5:assert abs(peak-env[0])<1e-12
        rows.append(dict(net=net,year=y,k=k,m=m,tap=tap,n=len(d['p']),joint=expected,test=x,peak=env[0],passed=int(not fail(env,lim).any())))
    return rows
def verify(tup):
    net,y,k,m,tap,expected,peak=tup
    d=make(net,k,m,y,30,tap)
    lim=limits(d,'joint')
    idx=np.arange(len(d['L']))
    rows=[]
    for x in [expected,round(expected+.01,2),5.]:
        a=series(d,1,x,idx)
        excess=(a/lim-1)*np.array([1,-1,1,1,1,1,1])
        t,j=np.unravel_index(excess.argmax(),excess.shape) if x!=5 else (a[:,0].argmax(),0)
        b,err,bal,it,q=snapshot(net,original_buses(net,d),d['p'],d['base'],d['L'][t],d['solar'][t],1,x,tap)
        assert np.all(abs(b-a[t])<LIMITS) and err<1e-7 and bal<.001
        if x==expected:assert not fail(b,lim).any()
        elif x!=5:assert fail(b,lim)[j]
        rows.append(dict(net=net,year=y,k=k,m=m,tap=tap,endpoint=expected,x=x,t=t,metric=metrics[j],value=b[j],limit=lim[j],
                         diff_V=max(abs(b[:2]-a[t,:2])),kcl_A=err,balance_VA=bal,load=d['L'][t].sum(),PV=x*d['solar'][t].sum(),q_kvar=q))
    return rows
def main(w):
    Q=pd.read_csv(OUT/'factorial.csv').query('T==5 and X==3 and I==50 and c==1')
    a=pd.read_csv(OUT/'factorial_pairs.csv').query('T==5 and X==3 and I==50 and ok')
    keys=['net','year','k']
    ix=a.pivot(index=keys,columns='tap',values='loss_at_test').dropna()
    ix.to_csv(OUT/'same_taps.csv')
    assert ix.index.is_unique
    cols=keys+['m','tap','joint','peak']
    jobs=Q.set_index(keys).loc[ix.index].reset_index()[cols]
    costly=a.query('tap==1.04 and wrong').set_index(keys)
    validation=Q.query('tap==1.04').set_index(keys).loc[costly.index].reset_index()[cols]
    for y in range(2010,2013):data(y,30)
    test(tuple(jobs.iloc[0].tolist()))
    with ThreadPoolExecutor(w) as pool: rows=[j for g in pool.map(test,jobs.itertuples(index=False,name=None)) for j in g]
    t=pd.DataFrame(rows);t.to_csv(OUT/'tap_probes.csv',index=False)
    summary=[]
    for (tap,x),q in t.groupby(['tap','test']):
        z=q.set_index(keys+['n','m']).unstack('m')
        gap=(z.joint[1]-z.joint[0]).round(2)
        s=(z.peak[0]-z.peak[1])
        u=np.where(abs(s)<1e-8,0,np.sign(s))
        loss=((abs(gap)-u*gap)/2*z.index.get_level_values('n')).round(4)
        if x==5:assert np.allclose(loss.to_numpy(),ix[tap].to_numpy())
        ok=z.passed.min(1)==1
        summary.append(dict(tap=tap,test=x,pairs=len(z),both=ok.sum(),distinct=(gap!=0).sum(),wrong=(u*gap<0).sum(),loss=loss.mean(),
                     wrong_pass=((u*gap<0)&ok).sum(),loss_pass=loss[ok].mean(),maximum=loss.max()))
    pd.DataFrame(summary).to_csv(OUT/'tap_summary.csv',index=False)
    rows=[j for tup in validation.itertuples(index=False,name=None) for j in verify(tup)]
    assert len(rows)==len(validation)*3
    pd.DataFrame(rows).to_csv(OUT/'high_checks.csv',index=False)
    print('verified',len(rows),flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 16)
