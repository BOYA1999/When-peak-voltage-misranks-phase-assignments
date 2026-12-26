"""Deterministic voltage offsets. The same perturbation applies to both candidates."""
from run import *
def stress(key):
    net,k,setting,offset=key
    rows=[]
    for m in (0,1):
        for c in (0,1):
            v=abs(simulate(net,k,m,c,source=1.02+(setting=='source')*offset,
                          knee=1.02-(setting=='sense')*offset)['v'])
            rows.append([net,k,m,c,setting,offset,v.max(),(v.max(1)>1.05).sum(),v.min()])
    return rows
if __name__=='__main__':
    profiles()
    simulate('R',0)
    with ThreadPoolExecutor(workers) as pool:
        data=[r for rs in pool.map(stress,[(net,k,s,o) for net in 'RC' for k in range(128)
               for s in ['source','sense'] for o in (-.005,.005)]) for r in rs]
    f=pd.DataFrame(data,columns=['net','k','m','c','setting','offset','peak','hours','vmin'])
    f.to_csv(res/'offsets.csv',index=False)
    g=pd.read_csv(res/'pairs.csv').set_index(['net','k'])
    for (setting,o),df in f.groupby(['setting','offset']):
        a=df.pivot(index=['net','k'],columns=['m','c'],values='peak')
        u=a[0,0]-a[1,0]
        v=a[0,1]-a[1,1]
        keep=(u*g.U>0)&(v*g.V>0)&g.flip
        print(setting,o,(u*v<0).sum(),keep.sum(),(keep&g.major).sum())
        g[setting+str(o)]=keep
    ok=g.iloc[:,-4:].all(axis=1)
    print('all offsets',ok.sum(),(g.major&ok).sum(),g[ok&g.major].index.tolist())
    g.to_csv(res/'stable.csv')
