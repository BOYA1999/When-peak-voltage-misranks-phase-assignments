"""One-factor controls for the California panel.

Run python curve_review.py [workers] after reproducing the benchmark and CA
pilot. The symmetric case uses only
the four static coordinates of IEEE Std 1547-2018, Table 8, Category B at
Vref=1 pu. All cases use active power priority and the specified activation
gate. This is neither a dynamic control model nor a compliance test.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys, time
from model import profiles, connection, UNIT
import numpy as np
import pandas as pd
from numba import njit

OUT = Path(__file__).resolve().parent / 'results'
# kVA/kW, activation fraction (strictly above), knee, width, injection branch
SET = {
    'main': (1.10, .05, 1.02, .06, False),
    'symmetric': (1.10, .05, 1.02, .06, True),
    'rating120': (1.20, .05, 1.02, .06, False),
    'gate000': (1.10, .00, 1.02, .06, False),
    'gate010': (1.10, .10, 1.02, .06, False),
    'soft': (1.10, .05, 1.02, .12, False),
    'late': (1.10, .05, 1.04, .06, False),
    'S1': (1., .05, 1.02, .06, False),
}
PF = np.tan(np.arccos(.97))

@njit(nogil=True)
def request(u, knee, width, symmetric):
    if u > knee:
        return min(1., (u-knee)/width)
    if symmetric and u < .98:
        return -min(1., (.98-u)/.06)
    return 0.

@njit(nogil=True)
def peak(z,e,L,S,x,rating,gate,knee,width,symmetric,times,screen):
    n=len(e)
    a=x*rating
    v=e.copy()
    i=np.empty(n, np.complex128)
    qlim=np.empty(n)
    vmax=-np.inf
    argmax=-1
    retries=0
    n_inject=0
    for j,t in enumerate(times):
        for h in range(n):
            p=x*S[t,h]
            qlim[h]=np.sqrt(max(0.,a*a-p*p)) if p>gate*x else 0.
        for attempt in range(3):
            relax=.72 if attempt==0 else (.32 if attempt==1 else .12)
            v[:]=e
            for it in range(400):
                err=0.
                inject=False
                for h in range(n):
                    q=.44*a*request(abs(v[h]),knee,width,symmetric)
                    q=min(qlim[h],max(-qlim[h],q))
                    if q<0.:inject=True
                    i[h]=((L[t,h]-x*S[t,h]+1j*(L[t,h]*PF+q))/v[h]).conjugate()
                for h in range(n):
                    goal=e[h]
                    for g in range(n):
                        goal-=z[h,g]*i[g]
                    delta=goal-v[h]
                    if not np.isfinite(abs(delta)):
                        raise ValueError("Nonfinite voltage update")
                    err=max(err,abs(delta))
                    v[h]+=relax*delta
                if err<1.e-10:break
            if err<1.e-10:break
        if err>=1.e-10:raise ValueError("Unconverged interval")
        retries+=int(attempt>0)
        n_inject+=int(inject)
        for h in range(n):
            if abs(v[h])>vmax:
                vmax=abs(v[h])
                argmax=j
        if screen and vmax>1.05:break
    return vmax,argmax,retries,n_inject

@njit(nogil=True)
def solve(z,e,L,S,rating,gate,knee,width,symmetric):
    # Reuse the no-generation portion of each annual trace. Both control
    # branches are off with no production, regardless of nominal PV size.
    times=np.arange(len(S))
    annual,t_peak,retries,inj=peak(z,e,L,S,5.,rating,gate,knee,width,symmetric,times,False)
    light=np.zeros(len(S),np.bool_)
    for t in times:
        for h in range(len(e)):
            if S[t,h]>0.:light[t]=True
    dark=times[~light]
    night,_,r,_=peak(z,e,L,S,0.,rating,gate,knee,width,symmetric,dark,False)
    retries+=r
    if night>1.05:
        return annual,np.nan,np.nan,night,retries,inj
    order=times[light]
    if light[t_peak]:
        j=np.searchsorted(order,t_peak)
        order[0],order[j]=order[j],order[0]
    above=np.nan
    for step in range(800,-1,-1):
        value,j,r,_=peak(z,e,L,S,step/100.,rating,gate,knee,width,symmetric,order,True)
        retries+=r
        if value<=1.05:
            return annual,step/100.,max(night,value),above,retries,inj
        above=value
        order[0],order[j]=order[j],order[0]
    return annual,np.nan,np.nan,above,retries,inj

def run_one(job):
    net,k,m,case=job
    b,p,z=connection(net,k,m)
    L,S=profiles()
    x=SET[case]
    ans=solve(z,1.02*UNIT[p],L,S,*x)
    return (case,net,k,m,*x,*ans)

def summarize(f,write=False):
    keys=['net','k','m']
    expected=(pd.concat([pd.read_csv(OUT/'external'/('CA_'+n+'.csv')) for n in 'RC'])
              .query('k<64').set_index(keys+['c']).sort_index())
    un=expected.xs(0,level='c')[['peak','upper']].rename(columns={'peak':'Upeak','upper':'Umax'})
    vr=expected.xs(1,level='c')
    assert len(f)==len(SET)*256 and not f.duplicated(['case']+keys).any()
    # A ceiling hit has no next step. Such pairs do not enter resolved counts.
    assert (f.max5>0).all() and f.Vmax.max()<=8 and f.next_failed.isna().equals(f.Vmax.eq(8))
    assert (f.next_failed.dropna()>1.05).all()
    assert f.admitted_peak.isna().equals(f.Vmax.isna()) and f.admitted_peak.max()<=1.05
    stats=[]
    pairs=[]
    for case in SET:
        t=f.loc[f.case==case].set_index(keys).sort_index().join(un,validate='1:1')
        assert len(t)==256 and t.Upeak.notna().all()
        if case in ('main','S1','soft','late'):
            src=pd.read_csv(OUT/(case+'.csv')).query('k<64 and c==1').set_index(keys).sort_index()
            np.testing.assert_allclose(src.peak,t.max5,atol=1e-10,rtol=0)
        if case=='main':
            np.testing.assert_allclose(t.Vmax,vr.upper,atol=1e-10,rtol=0,equal_nan=True)
        w=t.unstack('m')
        z=pd.DataFrame(index=w.index)
        z['case']=case
        z['peak_u']=w.Upeak[0]-w.Upeak[1]
        z['peak_v']=w.max5[0]-w.max5[1]
        z['gap_u']=(w.Umax[0]-w.Umax[1]).round(2)
        z['gap_v']=(w.Vmax[0]-w.Vmax[1]).round(2)
        z['resolved']=w[['Umax','Vmax']].notna().all(axis=1) & w[['Umax','Vmax']].lt(8).all(axis=1)
        z['tied']=z.resolved&((z.gap_u==0)|(z.gap_v==0))
        z['peak_flip']=(z.peak_u*z.peak_v<0)&(abs(z.peak_u)>1e-8)&(abs(z.peak_v)>1e-8)
        z['major_flip']=z.peak_flip&(abs(z.peak_u)>.001)&(abs(z.peak_v)>.001)
        z['capacity_flip']=z.resolved&(z.gap_u*z.gap_v<0)
        z['loss5']=(17*(abs(z.gap_v)+np.sign(z.peak_v.where(abs(z.peak_v)>1e-8,0))*z.gap_v)/2).round(5).where(z.resolved)
        pairs.append(z.reset_index())
        for net in ['R','C','all']:
            d=z if net=='all' else z.xs(net,level='net')
            stats.append(dict(case=case,net=net,pairs=len(d),peak_flip=d.peak_flip.sum(),major=d.major_flip.sum(),
                        resolved=d.resolved.sum(),tied=d.tied.sum(),capacity_flip=d.capacity_flip.sum(),mean_loss5=d.loss5.mean()))
    pairs=pd.concat(pairs,ignore_index=True)
    out=pd.DataFrame(stats)
    pairs['shared']=pairs.groupby(['net','k']).resolved.transform('all')
    common=pairs[pairs.shared]
    for ix,row in out.iterrows():
        g=common[common.case==row['case']]
        if row['net']!='all':g=g[g.net==row['net']]
        out.loc[ix,'shared_n']=len(g)
        out.loc[ix,'shared_tied']=g.tied.sum()
        out.loc[ix,'shared_flip']=g.capacity_flip.sum()
        out.loc[ix,'shared_loss5']=g.loss5.mean()
    for c in ('shared_n','shared_tied','shared_flip'):out[c]=out[c].astype(int)
    assert f.loc[~f.symmetric,'injection_hours5'].sum()==0
    if write:
        pairs.to_csv(OUT/'curve_pairs.csv',index=False)
        out.to_csv(OUT/'curve_summary.csv',index=False)
    else:
        for name,matrix in [('pairs',pairs),('summary',out)]:
            pd.testing.assert_frame_equal(matrix,pd.read_csv(OUT/('curve_'+name+'.csv')),check_dtype=False,check_exact=False,atol=1.e-10,rtol=1.e-10)
    print(out.to_string(index=False))
    print("Annual and search retries",f.retries.sum(),flush=True)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Keep assertions enabled.')
    if '--check' in sys.argv:
        summarize(pd.read_csv(OUT/'curve_runs.csv'))
    else:
        tic=time.time()
        L,S=profiles()
        assert S.max()<=min(s[0] for s in SET.values())
        np.testing.assert_allclose([request(v,1.02,.06,True) for v in [.91,.92,.95,.98,1.,1.02,1.05,1.08,1.09]],[-1,-1,-.5,0,0,0,.5,1,1])
        run_one(('R',0,0,'main'))
        with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 6) as pool:
            rows=[]
            for case in SET:
                jobs=[(n,k,m,case) for n in 'RC' for k in range(64) for m in (0,1)]
                rows.extend(pool.map(run_one,jobs))
                print(case,len(rows),round(time.time()-tic,1),'s',flush=True)
        f=pd.DataFrame(rows,columns='case net k m ratio gate knee width symmetric max5 Vmax admitted_peak next_failed retries injection_hours5'.split())
        f.to_csv(OUT/'curve_runs.csv',index=False)
        summarize(f,True)
