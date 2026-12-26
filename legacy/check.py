"""Validate the recomputed benchmark tables against model identities and fresh solver calls."""
from run import *
from summary import dwide
def read(n):
    return pd.read_csv(res/(n+'.csv'))
def check():
    q=read('main')
    g=read('pairs')
    v=read('validation')
    assert q.peak.notna().all() and not q.duplicated(["net","k","m","c"]).any()
    assert len(v)==192 and v.magnitude_error_pu.max()<1e-8 and v.kcl_error_A.max()<1e-7
    assert v.balance_error_VA.max()<1e-5
    u,y=dwide(q,'peak')
    for label, values in [('U',u),('V',y)]:
        pd.testing.assert_series_equal(values.sort_index(),g.set_index(['net','k'])[label].sort_index(),check_names=False,atol=1e-9,rtol=0)
    assert np.max(abs(g.V-g.U-g.contrib_same-g.contrib_cross))<1e-9
    assert read('mechanism').resid.max()<1e-8
    assert read('diag').groupby(['net','k','c']).peak.std().max()<1e-10
    a=read('frontier')
    assert a.complete.eq(a[['U0','U1','V0','V1']].notna().all(axis=1)).all()
    assert read('endpoints').peak.le(1.05).all()
    data=profiles()
    for n,k in q[['net','k']].drop_duplicates().groupby('net').head(2).itertuples(index=False,name=None):
        b,p=design(n,k)
        assert np.array_equal(np.bincount(p),[5,6,6])
        for m in (0,1):
            for c in (0,1):
                a1=simulate(n,k,m,c)
                row=q[(q.net==n)&(q.k==k)&(q.m==m)&(q.c==c)].iloc[0]
                mag=abs(a1['v'])
                assert abs(mag.max()-row.peak)<1e-8 and abs(a1['loss'].sum()-row.loss)<1e-4
                assert (mag.max(1)>1.05).sum()==row.hours
                assert np.max(np.hypot(a1['q'],data[1]*5))<=5.5+1e-8
    print('PASS: source, solver, peak attribution and endpoint checks.')
if __name__=='__main__':check()
