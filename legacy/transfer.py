"""Compare rankings at fixed nameplates with rankings by upper-voltage size."""
from summary import *
def analyse(name,grid,front):
    rows=[]
    for x in np.arange(81)/10:
        f=grid.loc[grid['size']==x].pivot(index='k',columns=['m','c'],values='peak')
        for c in (0,1):
            score=f[1,c]-f[0,c]
            score=score.where(abs(score)>1e-8,0)
            lag=8.5*(front.dv.abs()-np.sign(score)*front.dv)
            rows.extend([[name,x,c,k,r] for k,r in lag.dropna().items()])
    return rows
if __name__=='__main__':
    a=pd.read_csv(res/'sweep.csv')
    ft=pd.read_csv(res/'frontier.csv')
    light=pd.read_csv(res/'light.csv')
    assert light.stage.eq(0).sum()==41472
    g=light[light.peak<=1.05].groupby(['k','m','c'])['size'].max().unstack(['m','c'])
    assert g.max().max()<8 and not g.isna().any().any()
    f=pd.DataFrame(dict(U0=g[0,0],U1=g[1,0],V0=g[0,1],V1=g[1,1]))
    f['du']=(f.U0-f.U1).round(2)
    f['dv']=(f.V0-f.V1).round(2)
    f['floor']=light.groupby('k').vmin.min()
    f['max0']=light[light['size']==0].groupby('k').peak.max()
    f['sizeU_lost']=8.5*(abs(f.dv)-np.sign(f.du)*f.dv)
    f['fine_flip']=flip(f.du,f.dv)
    x=light[light['size']==5].pivot(index='k',columns=['m','c'],values='peak')
    f['peak_flip']=flip(x[0,0]-x[1,0],x[0,1]-x[1,1])
    f.to_csv(res/'light_frontier.csv')
    print('half load',len(f),f.peak_flip.sum(),f.fine_flip.sum(),(f.fine_flip&f.peak_flip).sum(),f['floor'].min(),(f['floor']>=.95).sum(),f['max0'].max(),f.sizeU_lost.mean())
    print(f.query('floor>=.95').fine_flip.sum())
    data=analyse('C_half',light[light.stage==0],f)
    for n in 'RC':
        df=ft[(ft.net==n)&ft.complete].set_index('k')
        data+=analyse(n,a[a.net==n],df)
    d=pd.DataFrame(data,columns=['network','size','c','k','lost'])
    d.to_csv(res/'transfer.csv',index=False)
    print(d[d['size'].isin([1.,2.,3.,4.,5.,6.,7.,8.])].groupby(['network','size','c']).lost.mean().unstack().round(4))
    # Paired Monte Carlo interval conditional on these profile and feeder choices.
    rng=np.random.default_rng(20261219)
    for ne,fr in [('R',ft[ft.net=='R'].set_index('k')),('C',ft[(ft.net=='C')&ft.complete].set_index('k')),('C_half',f)]:
        z=d[(d.network==ne)&(d['size']==5.)&(d.c==1)].set_index('k').lost
        diff=(z-fr.sizeU_lost).to_numpy()
        print(ne,'gap vs unity size',diff.mean(),np.quantile(rng.choice(diff,(10000,len(diff)),replace=True).mean(1),[.025,.975]))
