"""Prepare paired meter channels from the three pinned Ausgrid years. No imputation."""
from pathlib import Path
import numpy as np, pandas as pd,sys,json,hashlib,io
root=Path(__file__).resolve().parent
def process(y,src):
    raw=b'\n'.join(Path(src).read_bytes().splitlines())
    sha=hashlib.sha256(raw).hexdigest()
    f=pd.read_csv(io.BytesIO(raw),skiprows=1,encoding='latin1',keep_default_na=False,low_memory=False)
    assert f.Customer.nunique() == 300 and f.Customer.notna().all()
    t=[f'{j//2%24}:{j%2*30:02}' for j in range(1,49)]
    assert f.columns[5:53].tolist()==t
    days=pd.date_range(f'{y}-07-01',f'{y+1}-06-30')
    f.date=pd.to_datetime(f.date,format='%d-%b-%y' if y==2010 else '%d/%m/%Y',errors='raise')
    quality='Row Quality' in f.columns
    if y==2012:assert hashlib.sha256(b'\n'.join(raw.splitlines()[:60000])).hexdigest()=='eafe05387d2bbffe8c37d7b1e1be953f1c2c4219b881945bb8d5cf212853d096'
    audit=[]; loads=[]; sol=[]; ids=[]; meters={}
    for i,g in f.groupby('Customer',sort=True):
        status={'year':y,'id':i,'use':0,'quality_provided':quality,'reason':'incomplete','rows':len(g)}
        audit.append(status)
        if quality and g['Row Quality'].ne('').any():
            status['reason']='quality flag';continue
        cap=g['Generator Capacity'].unique()
        if len(cap)!=1 or not 0<cap[0]<np.inf:status['reason']='rating';continue
        if g.Postcode.nunique()!=1:status['reason']='location inconsistency';continue
        channels={}
        for name,a in g.groupby('Consumption Category'):
            a=a.set_index('date').sort_index()
            z=a[t].to_numpy(dtype=np.float64)
            if not a.index.equals(days) or not np.isfinite(z).all() or z.min()<0:break
            channels[name]=z
        else:
            if set(channels) not in [{'GC','GG'},{'GC','GG','CL'}]:continue
            l=2*(channels['GC']+channels.get('CL',0))
            s=2*channels['GG']/cap[0]
            m=int((l.max(1)==0).sum());n=int((s.max(1)==0).sum())
            status.update(kWp=cap[0],zero_L=m,zero_G=n,load_max=l.max(),pv_pu_max=s.max(),load_kWh=l.sum()/2,pv_kWh=channels['GG'].sum())
            if m>0 or n>14:status['reason']='zero days';continue
            if s.max()>1.10:status['reason']='PV above inverter rating';continue
            status.update(use=1,reason='included')
            ids.append(i);loads.append(l.ravel());sol.append(s.ravel())
            meters[i]=(int(g.Postcode.iloc[0]),cap[0])
    meta=pd.DataFrame(audit)
    print(y,len(f),sha,meta.groupby('reason').size().to_dict(),flush=True)
    meta.to_csv(root/f'qc{y}.csv',index=False)
    L=np.array(loads).T; S=np.array(sol).T
    assert L.shape==S.shape==(len(days)*48,len(ids)) and len(ids)>=33
    assert np.allclose(L.sum(0)/2,meta.query('use==1').load_kWh)
    assert np.allclose(S.sum(0)/2*meta.query('use==1').kWp,meta.query('use==1').pv_kWh)
    np.savez_compressed(root/f'au{y}.npz',L=L,solar=S,ids=np.array(ids),sha256=sha)
    return meters
if __name__=='__main__':
    files=[Path(q) for q in sys.argv[1:]]
    a={int(p.stem):process(int(p.stem),p) for p in files}
    if len(a)==3:
        common=set.intersection(*[set(h) for h in a.values()])
        ok=[i for i in sorted(common) if len(set(h[i] for h in a.values()))==1]
        print('Matched',len(common),'same postcode and capacity',len(ok),'union',len(set.union(*[set(h) for h in a.values()])))
        assert len(ok)>=33
        (root/'matched.json').write_text(json.dumps(ok))
