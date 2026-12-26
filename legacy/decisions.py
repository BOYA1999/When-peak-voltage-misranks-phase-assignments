from summary import *
def bounds():
    fine=pd.read_csv(res/'fine.csv')
    primary=pd.read_csv(res/'main.csv')
    q=pd.read_csv(res/'sweep.csv')
    t=pd.read_csv(res/'sizes.csv').query("limit==1.05").set_index(['net','k'])
    keys=['net','k','m','c']
    end=fine.query("peak<=1.05").sort_values('size').groupby(keys).tail(1)
    assert not end.empty and not (end.peak>1.05).any()
    ep=end.set_index(keys)['size'].unstack(['m','c'])
    bounds=pd.DataFrame(index=t.index)
    for m in [0,1]:
        for c in [0,1]:
            x='UV'[c]+str(m)
            bounds[x]=ep[m,c]
            assert np.nanmax(abs(bounds[x]-t[x]))<.09001
    bounds['du']=(bounds.U0-bounds.U1).round(2)
    bounds['dv']=(bounds.V0-bounds.V1).round(2)
    bounds['coarse_flip']=flip(t.du,t.dv)
    bounds['fine_flip']=flip(bounds.du,bounds.dv)
    u,v=dwide(primary,'peak')
    bounds['peak_flip']=flip(u,v)
    bounds['complete']=bounds[['U0','U1','V0','V1']].notna().all(axis=1)
    bounds['floor']=end.groupby(['net','k']).vmin.min()
    bounds['min0']=q[q['size']==0].groupby(['net','k']).vmin.min()
    bounds['max0']=q[q['size']==0].groupby(['net','k']).peak.max()
    for name,score in [('peakU',-u),('peakV',-v),('sizeU',bounds.du),('random',0.)]:
        bounds[name+'_lost']=((abs(bounds.dv)-np.sign(score)*bounds.dv)*8.5).where(bounds.complete)
    bounds.to_csv(res/'frontier.csv')
    print(bounds[bounds.fine_flip].round(3).to_string())
    for net,d in [('both',bounds),*bounds.groupby(level=0)]:
        a=d.query("complete")
        print(net,len(a),'no ties',((a.du*a.dv)!=0).sum(),'flips',a.fine_flip.sum(),'coarse',a.coarse_flip.sum(),'overlap',(a.coarse_flip&a.fine_flip).sum(),
            '>=.1',flip(a.du,a.dv,.09999).sum(),'peak overlap',(a.fine_flip&a.peak_flip).sum(),'peak',a.peak_flip.sum())
        print('tied',sum(a.du==0),sum(a.dv==0))
        print('loss',a.filter(like='_lost').mean().round(3).to_dict(),(17*abs(a[a.fine_flip].dv)).describe().round(3).to_dict())
        for floor in [.9,.95]:
            aa=a.query('floor>=@floor and min0>=@floor and max0<=1.05')
            print('floor',floor,len(aa),aa.fine_flip.sum(),aa.coarse_flip.sum())
    return end
def loadcheck(job):
    n,k,m,c,size=job
    load,solar=profiles()
    a=simulate(n,k,m,c,cap=size)
    b,p,z=connection(n,k,m)
    path=paths(n)[b]
    j=((load-size*solar+1j*(load*np.tan(np.arccos(.97))+a['q']))/a['v']).conj()*(1000/BASE)
    amp=np.array([codes[x[-1]][-1] for x in sections(n)])
    ne=np.abs(j@path)
    loading=max((ne/amp).max(),max((np.abs(j[:,p==ph]@path[p==ph])/amp).max() for ph in range(3)))
    return [n,k,m,c,size,np.abs(a['v']).max(),np.abs(a['v']).min(),loading]
if __name__=='__main__':
    end=bounds()
    profiles()
    simulate('R',0)
    with ThreadPoolExecutor(workers) as pool:
        rows=list(pool.map(loadcheck,end[['net','k','m','c','size']].itertuples(index=False,name=None)))
    d=pd.DataFrame(rows,columns=['net','k','m','c','size','peak','vmin','loading'])
    assert np.max(abs(d.peak.values-end.peak.values))<1e-9
    print('max relative loading',d.groupby('net').loading.max())
    d.to_csv(res/'endpoints.csv',index=False)
