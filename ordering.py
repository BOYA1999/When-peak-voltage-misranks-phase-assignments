"""Compute capacity differences by agreement between operating modes."""
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent/'extension'
K=['net','year','k']
def read(name):return pd.read_csv(base/'results'/(name+'.csv'))
def prepare(write=True):
    s=read('rating_reference_pairs').query('test==1')
    j=read('resolution').pivot(index=K,columns=['c','m'],values='joint')
    z=(j[0,1]-j[0,0])*(j[1,1]-j[1,0])
    category=pd.Series(np.select([z>0,z<0],['same','opposite'],default='tie'),index=j.index,name='ordering')
    s=s.join(category,on=K,validate='1:1')
    rows=[]
    for order in ('same','opposite','tie'):
        t=s[s.ordering==order]
        rows.append((order,len(t),t.distinct.sum(),t.loss.gt(0).sum(),round(t.loss.sum(),2)))
    assert sum(row[1] for row in rows) == len(s)
    totals=pd.DataFrame(rows,columns=['ordering','pairs','distinct_V','smaller_selected','sum_loss_kW'])
    target=base/'results'/'ordering_loss.csv'
    if write:totals.to_csv(target,index=False)
    else:pd.testing.assert_frame_equal(totals,pd.read_csv(target),check_dtype=False)
    a=read('common_rating')
    p=a[a.m==a.pick].set_index(K)
    b=a[a.m!=a.pick].set_index(K)
    assert p.index.is_unique and b.index.is_unique
    d=s[s.loss>0].set_index(K).sort_values('loss',ascending=False,kind='stable').copy()
    for stage in ['request','alternative']:
        d[stage]=1000*(p[stage+'_peak']-b[stage+'_peak'])
    assert (d.request<0).all()
    return d.reset_index()

if __name__ == '__main__':
    prepare()
