"""Scenario sensitivity, prospective phase-to-neutral faults and profile mappings.
These are illustrative assumptions, not field settings. IEC compliance is not tested.
"""
from external import *
from external import _series
# Operating screens are nested in this order. Flexible and strict are parallel scenarios.
scenarios={'band':(np.inf,np.inf,np.inf,np.inf),'quality':(.02,np.inf,np.inf,np.inf),
           'thermal':(.02,5,np.inf,np.inf),'current':(.02,5,np.inf,50),
           'reference':(.02,5,3,50),'strict':(.01,4,2,40),'relaxed':(.02,7.5,4,63)}
def make_limits(d,name):
    n=len(d['b'])
    v,s,r,i=scenarios[name]
    return np.array([1.05,.95,v,s*n,s*n*1000/(3*d['base']),r*n,i])
def fault(d):
    # 0.95 nominal prefault, source X/R=4, 4% transformer impedance,
    # 20% increase in real loop resistance. Inverters omitted.
    n=len(d['p'])
    zline=np.diag(d['z'])*d['base']**2/1000
    zline=1.2*zline.real+1j*zline.imag
    ret={}
    for s,label,amp in [(5,'ref',50),(7.5,'rel',63),(4,'str',40)]:
        zt=.04*(3*d['base']**2)/(1000*s*n)*(1+4j)/np.sqrt(17)
        fault=.95*d['base']/np.abs(zline+zt)
        ret[label+'_min_A']=np.min(fault)
        ret[label+'_min_multiple']=np.min(fault)/amp
        ret[label+'_n5']=int(np.sum(fault<5*amp))
        ret[label+'_n10']=int(np.sum(fault<10*amp))
    return ret
def extra(job):
    rec,=job
    src,net,k,m,c=[rec[t] for t in ('source','net','k','m','c')]
    r=dict(source=src,net=net,k=k,m=m,c=c)
    d=make(net,k,m,src)
    r.update(fault(d))
    a=args(d)
    first=np.unique([int(rec['tpeak']),int(rec['tvuf'])])
    order=np.r_[first,np.setdiff1d(np.arange(len(d['L'])),first)]
    top=round(rec['upper']*100) if pd.notna(rec['upper']) else -1
    env=np.array([rec.get('upper_'+f,np.nan) for f in metrics])
    assert top<0 or np.isfinite(env).all()
    ref=rec['joint']
    alt=ref
    for key in scenarios:
        lim=make_limits(d,key)
        r[key+'_0']=not fail(np.array([rec['base_'+f] for f in metrics]),lim).any()
        r[key+'_5']=not fail(np.array([rec[f] for f in metrics]),lim).any()
        if key=='reference':
            alt=ref
            assert r[key+'_5']==rec['joint_pass5'] and r[key+'_0']==rec['joint_pass0']
        elif key=='strict' and pd.isna(ref):
            alt=np.nan
        elif top<0:
            alt=np.nan
        elif not fail(env,lim).any():
            alt=top/100
        elif key in ('quality','thermal','current') and pd.isna(alt):pass
        else:
            initial=top
            if key in ('quality','thermal','current','strict'):initial=round(100*alt)
            step,passed,_,_,w=find(*a,c,order.copy(),lim,initial)
            alt=step/100 if step>=0 else np.nan
            if step>=0:assert len(passed)==len(d['L']) and not fail(envelope(passed),lim).any()
            if len(w):
                # Worst times first for subsequent screens (all timestamps still tested).
                i=int(w[-1,0])
                j=np.where(order==i)[0][0]
                order[0],order[j]=order[j],order[0]
        r[key]=alt
    for s,t in [('band','quality'),('quality','thermal'),('thermal','current'),('current','reference'),('reference','strict'),('relaxed','reference')]:
        assert np.nan_to_num(r[t],nan=-1)<=np.nan_to_num(r[s],nan=-1)
    for tier,short in [('strict','str'),('reference','ref'),('relaxed','rel')]:
        for mult in (5,10):
            r[tier+'_fault'+str(mult)]=r[tier] if r[short+'_n'+str(mult)]==0 else np.nan
    return r
def run_cases(src,net):
    f=pd.read_csv(OUT/f'{src}_{net}.csv')
    start=time.time()
    rows=[];locations=[]
    for k in sorted(f.k.unique()):
        d=make(net,int(k),0,src)
        ids=np.arange(1,18) if src=='CA' else np.load(HOME/'profiles'/'ausgrid.npz')['ids']
        for i,(b,p,idx) in enumerate(zip(d['b'],d['p'],d['ids'])):
            locations.append([src,net,k,i+1,b,p,(-p)%3,ids[idx]])
    with ThreadPoolExecutor(12) as pool:
        rows=list(pool.map(extra,[(r,) for r in f.to_dict('records')]))
    res=pd.DataFrame(rows)
    res.to_csv(OUT/f'{src}_{net}.eng.csv',index=False)
    pd.DataFrame(locations,columns='source net k service compact_bus phase0 phase1 profile_id'.split()).to_csv(OUT/f'{src}_{net}.map.csv',index=False)
    print(src,net,round(time.time()-start,2),res[list(scenarios)].count().values,flush=True)
if __name__=='__main__':
    for src in sys.argv[1:] or ['CA','AU','HR']:
        for net in NETS:run_cases(src,net)
