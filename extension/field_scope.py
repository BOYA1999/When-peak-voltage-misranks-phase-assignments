"""Influence of omitting a feeder flagged in the network documentation.
This post hoc deletion is a model sensitivity analysis, not field validation.
"""
from pathlib import Path
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parent/'results'
def read(stem):return pd.read_csv(base/(stem+'.csv'))
def calculate():
    key=['net','year','k']
    ref=read('rating_reference_pairs').query('test==1').copy()
    hour=read('matched_hour_1kw')
    m=read('matched_feasible')
    p=read('rating_three_pairs').query('test==1').copy()
    assert ref.passed.all() and p.passed.all()
    a=ref.merge(hour[key+['hour_gap','loss_1']],on=key,validate='1:1')
    np.testing.assert_allclose(a.loss,a.loss_1,atol=1e-7)
    assert len(a)==len(ref)==len(hour)
    q=m.merge(p[key+['tap','loss','distinct']],on=key+['tap'],validate='1:1',suffixes=('','_check'))
    assert len(q)==len(m)==len(p) and (q.distinct==q.distinct_check).all()
    np.testing.assert_allclose(q.loss,q.loss_check,atol=1e-7)
    assert (q.wrong==(q.loss>0)).all() and (q.groupby(key).tap.nunique()==3).all()
    rows=[]
    for omit in [False,True]:
        def row(d,study,tap):
            if omit:d=d[d.net!='17_2']
            has=study=='reference'
            rows.append(['omit_17_2' if omit else 'all',study,tap,d.net.nunique(),len(d),int(d.distinct.sum()),
                 int((d.loss>0).sum()),d.loss.sum(),d.loss.mean(),(d.hour_gap>1e-7).sum() if has else None,
                 d.hour_gap.mean() if has else None])
        row(a,'reference',1.02)
        for tap,d in m.groupby('tap'):row(d,'matched',tap)
    df=pd.DataFrame(rows,columns=['sample','comparison','source_pu','circuits','pairs','distinct','wrong',
        'loss_sum_kW','mean_loss_kW','hour_excess_count','hour_mean_kW'])
    return df
def check(write=False):
    v=calculate()
    target=base/'enwl_sensitivity.csv'
    if write:v.to_csv(target,index=False,float_format='%.12g')
    pd.testing.assert_frame_equal(v,pd.read_csv(target),check_dtype=False,rtol=1e-9,atol=1e-8)
    print(v.to_string(index=False))
    print('PASS. Exclusion of feeder 17/2, reference and matched comparisons.')
if __name__=='__main__':
    import argparse
    if not __debug__:raise SystemExit('Enable assertions.')
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true',help='Recompute and replace the sensitivity table.')
    check(parser.parse_args().write)
