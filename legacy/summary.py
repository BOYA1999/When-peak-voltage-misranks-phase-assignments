from run import *
def dwide(d,x):
    f=d.pivot(index=['net','k'],columns=['m','c'],values=x)
    return f[0,0]-f[1,0],f[0,1]-f[1,1]
def flip(x,y,tol=1e-8):
    return (x*y<0)&(abs(x)>tol)&(abs(y)>tol)
def summarize():
    a=pd.read_csv(res/'main.csv')
    g=pd.read_csv(res/'mechanism.csv')
    bal=pd.read_csv(res/'balanced.csv')
    records=[]
    for scenario in list(settings)+['balanced','first64']:
        df=pd.read_csv(res/(scenario+'.csv')) if scenario!='first64' else a[a.k<64]
        for net,d in df.groupby('net'):
            u,v=dwide(d,'peak')
            h,j=dwide(d,'hours')
            records.append(dict(setting=scenario,net=net,n=len(u),switch=flip(u,v).sum(),
                major=flip(u,v,.001).sum(),halfm=flip(u,v,.0005).sum(),hours=flip(h,j).sum(),
                med_gap=abs(v).median(),max_gap=abs(v).max(),med_low=d.low.median(),vmin=d.vmin.min()))
    out=pd.DataFrame(records)
    out.to_csv(res/'robustness.csv',index=False)
    print(out.pivot(index='setting',columns='net',values=['switch','major','hours']).to_string())
    u,v=dwide(a,'peak')
    h,j=dwide(a,'hours')
    comb=pd.DataFrame(dict(U=u,V=v,Uhours=h,Vhours=j,flip=flip(u,v),major=flip(u,v,.001),hflip=flip(h,j)))
    for name in ['p999','area','custhours','hours06','hours07','low','loss','neutral','vmin']:
        x,y=dwide(a,name)
        comb['U'+name]=x
        comb['V'+name]=y
        print(name,'reversed',flip(x,y).sum(),'denom',((abs(x)>1e-8)&(abs(y)>1e-8)).sum())
    def diff(name):
        r=g[g.ix<2].pivot(index=['net','k'],columns='ix',values=name)
        return r[0]-r[1]
    assert abs(diff('peak1')-v).max()<1e-10
    for name in ['same','other','contrib_same','contrib_cross']:comb[name]=diff(name)
    comb.to_csv(res/'pairs.csv')
    print('reversed cases',comb[comb.flip][['U','V','Uhours','Vhours','same','contrib_same','contrib_cross']].round(5).to_string())
    print('attribution residual',g.resid.max(), 'switch iff same change only',flip(u,comb.same).sum(), 'overlap', (flip(u,comb.same)&comb.flip).sum(),'cross dominates',((abs(comb.contrib_cross)>abs(comb.contrib_same))&comb.flip).sum())
    print('tail',comb.loc[comb.flip,'V'].abs().describe(),'greater than .001 overall',(abs(v)>.001).sum(),
          'conditional', ((abs(v)>.001)&comb.flip).sum())
    print('hours',comb.loc[comb.hflip,'Vhours'].abs().describe(), 'both',(comb.hflip&comb.flip).sum())
    print('threshold',[(x,flip(u,v,x).sum(),((abs(u)>x)&(abs(v)>x)).sum()) for x in (0,.0001,.0005,.001,.002)])
    print('low including both good',[(x,len(t:=a.groupby(['net','k']).vmin.min().loc[lambda y:y>=x]),comb.loc[t.index].flip.sum()) for x in [.9,.93,.95]])
    for n,aa in a.groupby('net'):
        print(n,'screen')
        f=aa.pivot(index='k',columns=['m','c'],values='peak')
        print('peaks increase',((f[0,1]>f[0,0]).sum()+(f[1,1]>f[1,0]).sum()))
        fg=aa.pivot(index='k',columns=['m','c'],values='hours')
        print('hours increase',((fg[0,1]>fg[0,0]).sum()+(fg[1,1]>fg[1,0]).sum()))
        print('below.95',(aa[aa.c==1].low>0).sum(),'below.90',(aa[aa.c==1].vmin<.9).sum())
        print('difference',aa.groupby('c')[['peak','hours','loss','q','neutral']].median().round(5))
        print('new hour any',sum(aa.newh>0))
    print('swap + six')
    decisions=[]
    for n,dd in g.groupby('net'):
        for ix in [[0,1],[0,6],list(range(6))]:
            f=dd[dd.ix.isin(ix)]
            def mat(x):return f.pivot(index='k',columns='ix',values=x).to_numpy()
            w=mat('peak0')
            s=mat('peak1')
            change=w.argmin(1)!=s.argmin(1)
            def reg(b,t):return t[np.arange(len(t)),b.argmin(1)]-t.min(1)
            loss=reg(w,s)
            print(n,ix,'changed',change.sum(),'reg>1mpu',(loss>.001).sum(),'both gaps>1',((loss>.001)&(reg(s,w)>.001)).sum(),'max',loss.max())
            for metric,target in [('train','test'),('early','late'),('peak','peak')]:
                Y=mat(target+'1')
                for rule,z in [('blind',Y.mean(1)-Y.min(1)),('unity',reg(mat(metric+'0'),Y)),('aware',reg(mat(metric+'1'),Y))]:
                    for k,x in enumerate(z):
                        decisions.append([n,k,{1:'pair',6:'swap',5:'all6'}[ix[-1]],metric,rule,x])
    dec=pd.DataFrame(decisions,columns=['net','k','choice','window','rule','regret'])
    dec.to_csv(res/'decisions.csv',index=False)
    print((dec.groupby(['choice','window','net','rule']).regret.mean()*1000).unstack().round(4))
    print('balanced',bal.groupby(['net','c'])[['peak','hours','low']].median())
    print('input',profiles()[0].sum(),profiles()[1].sum()*5)
def sizing():
    a=pd.read_csv(res/'sweep.csv')
    assert len(a)==82944
    b=pd.read_csv(res/'main.csv')
    assert np.max(abs(a[a['size']==5].peak.to_numpy()-b.peak.to_numpy()))<1e-9
    allrows=[]
    for limit in [1.05,1.06,1.07]:
        for net,d in a.groupby('net'):
            f=d.pivot(index=['k','m','c'],columns='size',values='peak')
            feasible=f<=limit
            q=feasible.mul(f.columns,axis=1).max(1).where(feasible.any(axis=1),np.nan)
            print(net,limit,'missing',q.isna().sum(),'right censored',(q==8).sum(),'re-entry',((feasible.astype(int).diff(axis=1)>0).any(axis=1)).sum())
            x=q.unstack(['m','c'])
            u=x[0,0]-x[1,0]
            v=x[0,1]-x[1,1]
            for k in x.index:
                allrows.append([net,k,limit,*x.loc[k,[(0,0),(1,0),(0,1),(1,1)]].values,u[k],v[k]])
            ok=(x.max(axis=1)<8)&(x.notna().all(axis=1))
            y=flip(u,v)&ok
            print('size',ok.sum(),y.sum(),(ok&(abs(u)>0)&(abs(v)>0)).sum(),'vv loss',abs(v[y]).describe().round(3).to_dict(),'median',x.median().to_list(),'u tie',sum(ok&(u==0)))
    out=pd.DataFrame(allrows,columns=['net','k','limit','U0','U1','V0','V1','du','dv'])
    out.to_csv(res/'sizes.csv',index=False)
    print(out[(out.limit==1.05)&(out.du*out.dv<0)].round(2).to_string(index=False))
if __name__=='__main__':
    summarize()
    sizing()
