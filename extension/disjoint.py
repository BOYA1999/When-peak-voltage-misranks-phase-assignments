"""Restricted repetition on the additional circuits, omitting the pilot panel."""
import engine as e
from run import single
from analyse import pairs,grouped,case_summary
import numpy as np,pandas as pd,json,time,sys
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from itertools import product
P=e.HOME/'profiles'
old=set(json.loads((P/'pilot.json').read_text()))
ids=sorted(set(json.loads((P/'matched.json').read_text()))-old)
nets=e.NETS[7:]
assert ids and not set(ids).intersection(old)
@lru_cache(None)
def alternate(year,k):
    seq=np.random.default_rng([6328,20261219,k]).permutation(ids)
    return np.r_[np.zeros(e.N[:7].sum(),dtype=int),np.resize(seq,e.N[7:].sum())]
def check(tab):
    assert len(tab)==len(nets)*3*8*2*2*2
    for key,q in tab.groupby(['year','k']):
        assert set(map(int,' '.join(q.ids).split()))==set(ids)
    for key,q in tab.groupby(['net','k']):assert q.ids.nunique()==1
    p=pairs(tab)
    p['panel']='restricted'
    p.to_csv(e.OUT/'disjoint_pairs.csv',index=False)
    grouped(p,['minutes','screen']).to_csv(e.OUT/'disjoint_summary.csv',index=False)
    grouped(p,['minutes','screen','year']).to_csv(e.OUT/'disjoint_year.csv',index=False)
    b=tab.set_index(['net','year','k','m','c'])
    z=b[b.minutes==30].copy()
    z['hourly']=b.loc[b.minutes==60,'joint']
    a=case_summary(z)
    pd.DataFrame([a]).to_csv(e.OUT/'disjoint_risk.csv',index=False)
    print(len(ids),a)
def main(w):
    start=time.time()
    e.panel=alternate
    for y in range(2010,2013):e.data(y,60)
    single((nets[0],2012,1,0))
    rows=[]
    with ThreadPoolExecutor(w) as pool:
        for j,rr in enumerate(pool.map(single,product(nets,range(2010,2013),range(8),range(2)))):
            rows.extend(rr)
            if (j+1)%48==0:print(j+1,round(time.time()-start,1),flush=True)
    tab=pd.DataFrame(rows);tab['panel']='restricted'
    tab.to_csv(e.OUT/'disjoint.csv',index=False)
    check(tab)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 16)
