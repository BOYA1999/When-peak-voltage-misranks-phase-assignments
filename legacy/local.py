"""Balancing service counts separately at each terminal, with same locations as main."""
from run import *
def balanced(net,k):
    b,_=design(net,k)
    rng=np.random.default_rng([20261218,9,int(net=='C'),k])
    groups=[np.flatnonzero(b==j) for j in np.unique(b)]
    p=np.empty(17,int)
    while True:
        for ix in groups:
            p[ix]=rng.permutation(np.tile(rng.permutation(3),2)[:len(ix)])
        if np.array_equal(np.bincount(p),[5,6,6]):break
    return b,p
def sample(job):
    net,k=job
    b,p=balanced(net,k)
    load,solar=profiles()
    rows=[]
    for m,ph in enumerate((p,(-p)%3)):
        node=3*(b-2)+ph
        z=busZ(net,'full')[np.ix_(node,node)]*1000/BASE**2
        for c in [0,1]:
            v,q,l,it=solve(z,1.02*UNIT[ph],load,5*solar,np.tan(np.arccos(.97)),5.,5.5,c,1.02,.06,.72 if c else 1.)
            a=np.abs(v)
            w=a.max(1)
            rows.append(dict(net=net,k=k,m=m,c=c,phases=''.join('ABC'[x] for x in ph),peak=w.max(),
                hours=(w>1.05).sum(),low=(a.min(1)<.95).sum(),vmin=a.min(),loss=l.sum(),train=w[train].max(),test=w[~train].max()))
    return rows
if __name__=='__main__':
    profiles()
    simulate('R',0)
    with ThreadPoolExecutor(workers) as pool:
        rows=[r for rs in pool.map(sample,[(n,k) for n in 'RC' for k in range(128)]) for r in rs]
    pd.DataFrame(rows).to_csv(res/'balanced.csv',index=False)
