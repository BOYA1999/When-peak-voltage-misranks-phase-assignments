"""Exact phasor attribution and deployment variations, 5 kW per service."""
from run import *
from itertools import permutations
def extra(job):
    net,k=job
    b,p=design(net,k)
    load,solar=profiles()
    s=load*(1+1j*np.tan(np.arccos(.97)))-5*solar
    rng=np.random.default_rng([88,int(net=='C'),k])
    possibilities=[(i,j) for i in np.where(p==1)[0] for j in np.where(p==2)[0] if b[i]!=b[j]]
    i,j=possibilities[rng.integers(len(possibilities))]
    alt=p.copy()
    alt[i],alt[j]=alt[j],alt[i]
    data=[]
    for ix,perm in enumerate(list(permutations(range(3)))+[None]):
        ph=np.array(perm)[p] if perm else alt
        node=3*(b-2)+ph
        z=busZ(net,'full')[np.ix_(node,node)]*1000/BASE**2
        r=dict(net=net,k=k,ix=ix,mapping=''.join('ABC'[x] for x in perm) if perm else f'swap_{i+1}_{j+1}')
        for c in (0,1):
            v,q,loss,it=solve(z,1.02*UNIT[ph],load,5*solar,np.tan(np.arccos(.97)),5.,5.5,c,1.02,.06,.72 if c else 1.)
            a=np.abs(v)
            w=a.max(1)
            r.update({f'peak{c}':w.max(),f'hours{c}':(w>1.05).sum(),f'train{c}':w[train].max(),f'test{c}':w[~train].max(),
                      f'early{c}':w[:4380].max(),f'late{c}':w[4380:].max(),f'lows{c}':(a.min(1)<.95).sum(),f'loss{c}':loss.sum()})
            if not c:
                u=v
        if ix<2:
            di=((s+1j*q)/v-s/u).conj()
            same=ph[:,None]==ph
            ds=-di@(z*same).T
            dx=-di@(z*~same).T
            r['resid']=np.abs(v-u-ds-dx).max()
            r['same']=np.abs(u+ds).max()
            r['other']=np.abs(u+dx).max()
            r['contrib_same']=(r['same']-r['peak0']+r['peak1']-r['other'])/2
            r['contrib_cross']=r['peak1']-r['peak0']-r['contrib_same']
            t,h=np.unravel_index(a.argmax(),a.shape)
            r['critical_t']=t
            r['critical_home']=h+1
            r['same_at_peak']=np.real(ds[t,h]*np.conj((v[t,h]+u[t,h])))/(abs(v[t,h])+abs(u[t,h]))
            r['cross_at_peak']=np.real(dx[t,h]*np.conj((v[t,h]+u[t,h])))/(abs(v[t,h])+abs(u[t,h]))
        data.append(r)
    return data
if __name__=='__main__':
    profiles()
    simulate('R',0)
    with ThreadPoolExecutor(workers) as pool:
        rows=[r for rs in pool.map(extra,[(n,k) for n in 'RC' for k in range(128)]) for r in rs]
    out=pd.DataFrame(rows)
    assert out.resid.max()<1e-8
    out.to_csv(res/'mechanism.csv',index=False)
