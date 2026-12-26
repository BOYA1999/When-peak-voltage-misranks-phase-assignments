"""Reconstruct and compare choices using locally calculated voltage peaks."""
from pathlib import Path
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parent/'extension'
res=base/'results'
def recover():
    key=['net','year','k']
    r=pd.read_csv(res/'resolution.csv')
    assert (r.minutes==30).all()
    by=r.groupby(key,sort=True)
    assert (by.size()==4).all()
    good=(by.joint.count()==4)&(by.joint.max()<8)
    eligible=good&(by.pass0.min()==1)
    z=pd.read_csv(res/'probe_runs.csv').query('kind=="probe" and c==1 and x==1')
    z=z.merge(r.query('c==1')[key+['m','joint']],on=key+['m'],validate='one_to_one')
    w=z.set_index(key+['m']).unstack('m')
    w=w.loc[eligible[eligible].index].copy()
    assert (w.steps==0).all().all() and (w.n[0]==w.n[1]).all()
    d=w.peak[0]-w.peak[1]
    assert (d.abs()>1e-8).all()
    delta=(w.joint[1]-w.joint[0])*w.n[0]
    adv=(np.sign(d)*delta).round(5)
    f=pd.DataFrame({'gap':d.abs(),'advantage':adv,'loss':(-adv).clip(lower=0),'distinct':adv.ne(0)})
    s=pd.read_csv(res/'rating_reference_pairs.csv').query('test==1').set_index(key).sort_index()
    assert f.index.equals(s.index)
    np.testing.assert_allclose(f.loss,s.loss,rtol=0,atol=1e-9)
    np.testing.assert_allclose(f.gap,s.peak_delta.abs(),rtol=0,atol=1e-12)
    assert np.all(f.distinct==s.distinct)
    return f.reset_index()

def summarize(f,write=True):
    rows=[]
    def row(kind,label,x):
        rows.append(dict(subset=kind,value=label,pairs=len(x),distinct=x.distinct.sum(),
            wrong=x.loss.gt(0).sum(),kW_total=x.loss.sum(),kW_mean=x.loss.mean(),kW_max=x.loss.max()))
    for t in [0,.0001,.0005,.001,.002]:
        row('min_abs_gap_pu',f'{t:.4f}',f[f.gap>=t])
    for n in sorted(f.net.unique()):
        row('omit_network',n,f[f.net!=n])
        row('network',n,f[f.net==n])
    for y in sorted(f.year.unique()):row('start_year',str(y),f[f.year==y])
    largest = f.groupby('net').loss.sum().nlargest(2).index
    row('omit_both',' and '.join(k.replace('_','/') for k in largest),f[~f.net.isin(largest)])
    table=pd.DataFrame(rows)
    gaps=table.query('subset=="min_abs_gap_pu"')
    assert gaps.pairs.is_monotonic_decreasing
    assert (gaps.wrong <= gaps.distinct).all()
    assert (gaps.distinct <= gaps.pairs).all()
    if write:table.to_csv(res/'peak_margin.csv',index=False,float_format='%.10f')
    return table


if __name__=='__main__':
    summarize(recover())
