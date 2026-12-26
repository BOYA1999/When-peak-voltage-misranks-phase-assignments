"""Offline provenance tests, paired-resolution and endpoint checks."""
from external import *
def verify():
    check_id='eafe05387d2bbffe8c37d7b1e1be953f1c2c4219b881945bb8d5cf212853d096'
    h=np.load(HOME/'profiles'/'ausgrid.npz')
    meta=pd.read_csv(HOME/'profiles'/'ausgrid_qc.csv').query('use==1')
    assert str(h['sha'])==check_id and np.array_equal(h['ids'],meta.id.to_numpy())
    assert np.allclose(h['L'].sum(0)/2,meta.load_kWh)
    assert np.allclose(h['solar'].sum(0)*meta.kWp.to_numpy()/2,meta.pv_kWh)
    assert h['solar'].max()<1.1 and h['L'].shape==(17520,31)
    q=pd.read_csv(OUT/'operating.csv')
    assert not q.empty and q.groupby(['source','net','k','m','c']).size().eq(1).all()
    for src in ['CA','AU','HR']:
        for net in NETS:
            d=make(net,1,0,src)
            b=make(net,1,1,src)
            assert np.array_equal(d['b'],b['b']) and np.array_equal(d['ids'],b['ids']) and np.array_equal(b['p'],(-d['p'])%3)
            if src=='AU':
                assert len(set(d['ids']))==len(d['ids'])
                agg=make(net,1,0,'HR')
                for key in ['L','solar']:assert np.array_equal(d[key].reshape(-1,2,len(d['p'])).mean(1),agg[key])
            log=pd.read_csv(OUT/f'{src}_{net}.log.csv')
            assert (log.rejected==log.top-log.step).all()
            part=q[(q.source==src)&(q.net==net)]
            for field in ['upper','joint']:
                valid=part[part[field].notna()]
                env=valid[[field+'_'+s for s in metrics]].values
                assert np.isfinite(env).all() and not any(fail(a,limits(d,field)).any() for a in env)
                if src=='AU' and len(valid):
                    row=valid.iloc[0]
                    rec=make(net,int(row.k),int(row.m),src)
                    t=series(rec,int(row.c),row[field],np.arange(len(rec['L'])))
                    assert np.allclose(envelope(t),env[0],rtol=0,atol=1e-8)
    i=pd.read_csv(OUT/'influence.csv')
    skipped=i[~i.uses_peak]
    np.testing.assert_allclose(skipped.swap_profile,skipped.joint,equal_nan=True,rtol=0,atol=1e-10)
    paths=[HOME/'results'/f'independent{suffix}.csv' for suffix in ('','_boundaries','_reversals')]
    v=pd.concat([pd.read_csv(path) for path in paths if path.exists()])
    assert v[['abs_diff_peak_pu','abs_diff_vmin_pu']].max().max()<4e-11 and v.abs_diff_vuf_ratio.max()<7e-12
    assert v.abs_diff_kva.max()<9e-9 and v.abs_diff_phase_A.max()<2.4e-8
    print('PASS: service mappings, energy, temporal aggregation and independent solver checks.')
if __name__=='__main__':verify()
