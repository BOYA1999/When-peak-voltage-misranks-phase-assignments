"""Single-phase services on four-conductor radial circuits. Units kW, kvar, ohm, pu."""
from pathlib import Path
from functools import lru_cache
import json,hashlib
import numpy as np
import pandas as pd
from numba import njit

HOME=Path(__file__).resolve().parent
BASE=400/np.sqrt(3)
UNIT=np.exp(-2j*np.pi*np.arange(3)/3)
codes={'UG1':(.162,.747,.673,.651,.673,430),'UG3':(.822,.797,.719,.697,.719,180),
       'OH1':(.491,.777,.505,.462,.436,248.5),'OH2':(1.320,.812,.505,.462,.436,125),
       'OH3':(2.016,.825,.505,.462,.436,96)}
def sections(net):
    if net=='R':
        return [(j-1,j,35,'UG1') for j in range(2,11)]+[(i,j,m,'UG3') for i,j,m in
           [(3,11,30),(4,12,35),(12,13,35),(13,14,35),(14,15,30),(6,16,30),(9,17,30),(10,18,30)]]
    assert net=='C'
    return [(j-1,j,30,'OH1') for j in range(2,10)]+[(i,j,30,'OH'+str(k)) for i,j,k in
        [(3,10,2),(10,11,2),(11,12,3),(11,13,3),(10,14,3),(5,15,2),(15,16,2),(15,17,3),(16,18,3),(8,19,3),(9,20,3)]]

def grid(net):
    out=[]
    for i,j,m,c in sections(net):
        r,*x,rating=codes[c]
        z=.049+r*np.eye(4)+1j*np.array(x)[np.abs(np.subtract.outer(np.arange(4),np.arange(4)))]
        out.append((i,j,z*m/1000))
    return out

def design(net,k):
    rng=np.random.default_rng([20261218, int(net=='C'), k])
    sites=np.repeat([11,15,16,17,18],[1,4,5,3,4]) if net=='R' else np.repeat([12,13,14,17,18,19,20],[3,3,3,4,1,2,1])
    return rng.permutation(sites),rng.permutation(np.repeat(np.arange(3),[5,6,6]))

@lru_cache(None)
def profiles():
    d=HOME/'inputs'
    hashes={f['file']:f['sha256'] for f in json.loads((d/'manifest.json').read_text())['files']}
    a=[]
    for k in range(1,18):
        p=d/f'Building_{k}.csv'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.name]
        a.append(pd.read_csv(p)[['non_shiftable_load','solar_generation']].values)
    a=np.array(a)
    assert a.shape==(17,8760,2) and np.isfinite(a).all() and a.min()>=0
    return a[:,:,0].T.copy(),a[:,:,1].T.copy()/1000

D=np.column_stack((np.eye(3),-np.ones(3)))
@lru_cache(None)
def paths(net):
    g=grid(net)
    path=np.zeros((len(g)+2,len(g)))
    for b,(i,j,z) in enumerate(g):
        path[j]=path[i]
        path[j,b]=1
    return path

@lru_cache(None)
def busZ(net,variant):
    g=grid(net)
    p=paths(net)[2:]
    z=np.array([x[-1] for x in g])
    if variant=='earth':
        # Ideal source neutral. Additional 40-ohm electrodes at each remote bus.
        zbus=np.einsum('ib,jb,bkl->ikjl',p,p,z).reshape(4*len(g),-1)
        zn=zbus[:,3::4]
        zbus-=zn@np.linalg.solve(40*np.eye(len(g))+zn[3::4,:],zn.T)
        d=np.kron(np.eye(len(g)),D)
        return d@zbus@d.T
    eff=D@z@D.T
    if variant in ['sym','diag','pureR']:
        d=np.trace(eff,axis1=1,axis2=2)/3
        o=(eff.sum((1,2))-3*d)/6
        if variant=='diag':o*=0
        eff=(d-o)[:,None,None]*np.eye(3)+o[:,None,None]
        if variant=='pureR':eff=eff.real+0j
    result=np.einsum('ib,jb,bkl->ikjl',p,p,eff).reshape(3*len(g),-1)
    if variant=='trafo':
        zt=.0032+.0128j if net=='R' else .0053+.0213j
        result+=np.kron(np.ones((len(g),len(g))),zt*np.eye(3))
    return result

def connection(net,k,mirror=0,variant='full'):
    b,p=design(net,k)
    if mirror:p=(-p)%3
    ix=3*(b-2)+p
    z=busZ(net,variant)[np.ix_(ix,ix)]
    return b,p,z*1000/BASE**2

@njit(cache=True,nogil=True)
def solve(z,e,load,pv,pf,cap,rating,gain,knee,width,relax):
    nt,n=pv.shape
    vout=np.empty((nt,n),np.complex128)
    qout=np.zeros_like(pv)
    loss=np.empty(nt)
    cur=np.empty(n,np.complex128)
    lim=np.empty(n)
    itmax=0
    for t in range(nt):
        v=vout[t]
        for i in range(n):
            v[i]=e[i]
            lim[i]=np.sqrt(max(0.,rating**2-pv[t,i]**2)) if pv[t,i]>.05*cap else 0.
        for it in range(400):
            err=0.
            for i in range(n):
                q=min(lim[i],gain*.44*rating*min(1.,max(0.,(abs(v[i])-knee)/width)))
                qout[t,i]=q
                cur[i]=((load[t,i]-pv[t,i]+1j*(load[t,i]*pf+q))/v[i]).conjugate()
            for i in range(n):
                h=e[i]
                for j in range(n):h-=z[i,j]*cur[j]
                dv=h-v[i]
                err=max(err,abs(dv))
                v[i]+=relax*dv
            if err<1e-10:break
        if it==399 or not np.isfinite(err):raise ValueError('Unconverged hour')
        itmax=max(itmax,it+1)
        ll=0.
        for i in range(n):ll+=((e[i]-v[i])*cur[i].conjugate()).real
        loss[t]=ll
    return vout,qout,loss,itmax

def simulate(net,k,mirror=0,control=1,variant='full',cap=5.,size=1.1,pf=.97,source=1.02,knee=1.02,width=.06,idx=None,data=None):
    b,p,z=connection(net,k,mirror,variant)
    l,s=profiles() if data is None else data
    if idx is not None:l,s=l[idx],s[idx]
    pv=s*cap
    e=UNIT[p]*source
    try:
        v,q,loss,it=solve(z,e,l,pv,np.tan(np.arccos(pf)),cap,cap*size,control,knee,width,.72 if control else 1.)
    except ValueError:
        v,q,loss,it=solve(z,e,l,pv,np.tan(np.arccos(pf)),cap,cap*size,control,knee,width,.32)
    return dict(v=v,q=q,loss=loss,it=it)
