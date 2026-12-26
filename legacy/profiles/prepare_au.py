"""Build paired subhourly inputs from original energy channels. No simulated PV."""
import argparse,io,hashlib
from pathlib import Path
import numpy as np,pandas as pd
here=Path(__file__).resolve().parent
def process(raw):
    rows=raw.splitlines()[:60000]
    assert hashlib.sha256(b'\n'.join(rows[:12899])).hexdigest()=='3011a4fc40a97eb69287f42b4b30f9dbcc26fe09ac3ca6fe9851cb9a832ebbd9'
    df=pd.read_csv(io.BytesIO(b'\n'.join(rows)),skiprows=1,keep_default_na=False)
    t=[f'{j//2%24}:{j%2*30:02}' for j in range(1,49)]
    days=pd.date_range('2012-07-01','2013-06-30')
    assert df.columns[5:53].tolist()==t
    df['date']=pd.to_datetime(df.date,format='%d/%m/%Y')
    qc=[]; L=[];S=[]
    replacement_saved=False
    # The last ID may be truncated by extraction.
    for idx,g in df.groupby('Customer'):
        if idx==df.Customer.max():break
        meta={'id':idx,'use':0,'reason':'incomplete'}
        qc.append(meta)
        if g['Row Quality'].ne('').any():
            meta['reason']='quality flag';continue
        caps=g['Generator Capacity'].unique()
        if len(caps)!=1 or not 0<caps[0]<np.inf:continue
        h={}
        for cat,z in g.groupby('Consumption Category'):
            z=z.sort_values('date').set_index('date')
            a=z[t].apply(pd.to_numeric,errors='coerce').to_numpy(float)
            if not z.index.equals(days) or not np.isfinite(a).all() or a.min()<0:break
            h[cat]=a*2
        else:
            if set(h) not in ({'GG','GC'},{'GG','GC','CL'}):continue
            l=h['GC']+h.get('CL',0)
            s=h['GG']/caps[0]
            dz=int((l.max(1)==0).sum());gz=int((s.max(1)==0).sum())
            meta.update(kWp=caps[0],load_kWh=l.sum()/2,pv_kWh=h['GG'].sum()/2,zero_L=dz,zero_G=gz,load_max=l.max(),solar_max=s.max())
            if dz>0 or gz>14:meta['reason']='zero days';continue
            if s.max()>1.10:meta['reason']='PV above inverter rating';continue
            if len(L)>=31:
                if not replacement_saved:
                    replacement_saved=True
                    np.savez_compressed(here/'replacement.npz',L=l.ravel(),solar=s.ravel(),id=idx)
                meta['reason']='beyond panel';continue
            assert abs(s.sum()*caps[0]/2-meta['pv_kWh'])<1e-7
            meta.update(use=1,reason='included')
            L.append(l.ravel());S.append(s.ravel())
    d=pd.DataFrame(qc)
    print(d.groupby('reason').size())
    d.to_csv(here/'ausgrid_qc.csv',index=False)
    assert len(L)==31 and replacement_saved
    assert len(rows)==60000
    digest=hashlib.sha256(b'\n'.join(rows)).hexdigest()
    assert digest=='eafe05387d2bbffe8c37d7b1e1be953f1c2c4219b881945bb8d5cf212853d096'
    print('Source',digest)
    np.savez_compressed(here/'ausgrid.npz',L=np.array(L).T,solar=np.array(S).T,ids=d.query('use==1').id.to_numpy(),sha=digest)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('file',type=Path)
    arg=parser.parse_args()
    process(arg.file.read_bytes())
