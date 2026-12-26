"""Four-wire transfer experiments. Sizes denote nominal PV kW per service.
The search checks every larger grid point on at least one violating snapshot.
"""
import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']: os.environ[key]='1'
import model as old
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np, pandas as pd
from numba import njit
import time,sys
HOME=Path(__file__).resolve().parent
OUT=HOME/'results'
OUT.mkdir(exist_ok=True,parents=True)
NETS=['R','C']+pd.read_csv(HOME/'grid'/'strata.csv').net.tolist()
metrics=['peak','vmin','vuf','kva','phase_A','export_kw','service_A']
@lru_cache(None)
def feeder(net):
    if net in ['R','C']:
        lines=old.grid(net)
        parent=np.array([-1]+[i-1 for i,j,z in lines])
        Z=np.array([np.zeros((4,4),complex)]+[z for i,j,z in lines])
        base=old.BASE
        sites=None
        native=None
    else:
        from grid.enwl import case
        a=case(net)
        parent,Z,sites=np.array(a['parent']),np.array(a['Z']),np.array(a['service'])
        native=np.array(a['phase'])[sites]
        base=416/np.sqrt(3.)
    assert parent[0]==-1
    path=np.zeros((len(parent),len(parent)),float)
    for node in range(1,len(parent)):
        j=node
        while j!=0:
            assert not path[node,j] and j>0
            path[node,j]=1.
            j=parent[j]
    Ze=old.D@Z@old.D.T
    return parent,Z,base,sites,native,path,Ze


import json
N=np.array([17,17]+pd.read_csv(HOME/'grid'/'strata.csv').services.tolist())
OFF=N.cumsum()-N
@lru_cache(None)
def data(year,minutes):
    if minutes==60:
        L,S,h=data(year,30)
        return L.reshape(-1,2,L.shape[1]).mean(1),S.reshape(-1,2,S.shape[1]).mean(1),h
    assert minutes==30
    with np.load(HOME/'profiles'/f'au{year}.npz') as a:
        return a['L'],a['solar'],a['ids']
@lru_cache(None)
def panel(year,k):
    ids=json.loads((HOME/'profiles'/'matched.json').read_text()) if k<8 else data(year,30)[2]
    order=np.random.default_rng([20261219,0 if k<8 else year,k]).permutation(ids)
    assert N.max()<=len(order)<=N.sum()
    return np.resize(order,N.sum())
def make(net,k,m,year=2012,minutes=30,tap=1.02):
    parent,Z,base,sites,native,path,Ze=feeder(net)
    rng=np.random.default_rng([20261219,NETS.index(net),k])
    if sites is None:
        b,p=old.design(net,k)
        b=b-1
    else:
        b=rng.permutation(sites)
        # The first case uses the recorded phases. Others preserve phase counts.
        p=native[np.argsort(sites)[np.searchsorted(np.sort(sites),b)]] if k%8==0 else rng.permutation(native)
    p=np.array(p,dtype=np.int64)
    if m:p=(-p)%3
    n=len(b)

    L0,S0,h=data(year,minutes)
    off=OFF[NETS.index(net)]
    ids=panel(year,k)[off:off+n]
    j=np.searchsorted(h,ids)
    assert np.array_equal(h[j],ids) and len(np.unique(ids))==n==N[NETS.index(net)]
    L,solar=np.ascontiguousarray(L0[:,j]),np.ascontiguousarray(S0[:,j])
    vbus,ix=np.unique(b,return_inverse=True)
    shared=np.einsum('ib,jb,bkl->ikjl',path[vbus],path[b],Ze,optimize=True)
    zz=shared[:,:,np.arange(n),p]*1000/base**2
    z=np.ascontiguousarray(zz[ix,p,:])
    z1=np.ascontiguousarray(np.einsum('i,bih->bh',old.UNIT.conj()/3,zz))
    z2=np.ascontiguousarray(np.einsum('i,bih->bh',old.UNIT/3,zz))
    return dict(net=net,k=k,m=m,source=tap,year=year,minutes=minutes,base=base,parent=parent,Z=Z,b=b,p=p,ids=ids,L=L,solar=solar,z=z,z1=z1,z2=z2,e=tap*old.UNIT[p])

pf=np.tan(np.arccos(.97))
@njit(nogil=True,cache=True)
def _series(z,z1,z2,e,p,base,L,S,c,x,idx,lim):
    # Direct symmetrical-component projections from the full four-conductor model.
    n=len(p)
    out=np.empty((len(idx),7))
    cur=np.empty(n,np.complex128)
    v=e.copy()
    imax=np.empty(n)
    ph=np.empty(3,np.complex128)
    for row,t in enumerate(idx):
        for i in range(n):
            imax[i]=x*np.sqrt(max(0.,1.21-S[t,i]**2)) if S[t,i]>.05 and c else 0.
        for trial in range(3):
            relax=(.72 if c else 1.) if trial==0 else (.32 if trial==1 else .12)
            v[:]=e
            for it in range(400):
                err=0.
                for i in range(n):
                    q=min(imax[i],.484*x*min(1.,max(0.,(abs(v[i])-1.02)/.06)))
                    cur[i]=((L[t,i]-x*S[t,i]+1j*(L[t,i]*pf+q))/v[i]).conjugate()
                for i in range(n):
                    h=e[i]
                    for j in range(n): h-=z[i,j]*cur[j]
                    dv=h-v[i]
                    err=max(err,abs(dv))
                    v[i]+=relax*dv
                if err<1e-10:break
            if err<1e-10:break
        if err>=1e-10:raise ValueError("nonconverged power flow")
        peak=0.
        floor=10.
        ph[:]=0j
        st=0j
        service=0.
        for i in range(n):
            vv=abs(v[i])
            peak=max(peak,vv)
            floor=min(floor,vv)
            ph[p[i]]+=cur[i]
            st+=e[i]*cur[i].conjugate()
            service=max(service,abs(cur[i]))
        vuf=0.
        for i in range(len(z1)):
            pos=abs(e[0])+0j
            neg=0j
            for j in range(n):
                pos-=z1[i,j]*cur[j]
                neg-=z2[i,j]*cur[j]
            vuf=max(vuf,abs(neg)/abs(pos))
        out[row,0]=peak
        out[row,1]=floor
        out[row,2]=vuf
        out[row,3]=abs(st)
        out[row,4]=max(abs(ph[0]),abs(ph[1]),abs(ph[2]))*1000/base
        out[row,5]=-st.real
        out[row,6]=service*1000/base
        if not np.isfinite(peak+floor+vuf+abs(st)):raise ValueError('nonfinite')
        if len(lim):
            for u in range(7):
                if (u==1 and floor<lim[u]) or (u!=1 and out[row,u]>lim[u]):
                    return out[:row+1],u
    return out,-1

def args(d):
    return tuple(d[t] for t in ('z','z1','z2','e','p','base','L','solar'))
def series(d,c,x,idx):
    return _series(*args(d),c,float(x),np.asarray(idx,dtype=np.int64),np.empty(0))[0]
def envelope(a):
    b=a.max(0)
    b[1]=a[:,1].min()
    return b
def limits(d,scheme):
    n=len(d['b'])
    # Transformer allocation and reverse-power pickups are scenarios, not site settings.
    cap={'tight':4.,'wide':7.5}.get(scheme,5.)*n
    rev={'low32':2.,'high32':4.}.get(scheme,3.)*n
    if scheme=='upper':return np.array([1.05,-np.inf]+[np.inf]*5)
    return np.array([1.05,.95,.02,cap,cap*1000/(3*d['base']),rev,50.])
def fail(a,lim):
    r=a>lim
    r[1]=a[1]<lim[1]
    return r
@njit(nogil=True,cache=True)
def find(z,z1,z2,e,p,base,L,S,c,idx,lim,start):
    # Front-load earlier violations, then test the entire time axis before acceptance.
    codes=np.zeros(7,np.int64)
    checks=0
    witness=np.empty((start+1,2),np.int64)
    for step in range(start,-1,-1):
        a,u=_series(z,z1,z2,e,p,base,L,S,c,step/100.,idx,lim)
        checks+=len(a)
        if u<0:
            return step,a,codes,checks,witness[:start-step]
        j=len(a)-1
        witness[start-step,0]=idx[j]
        witness[start-step,1]=u
        codes[u]+=1
        idx[0],idx[j]=idx[j],idx[0]
    return -1,np.empty((0,7)),codes,checks,witness
