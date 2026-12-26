"""Validate snapshots with an unreduced ABCN sparse Newton power flow.

Run python independent.py after preparing the profiles. This independently
rereads ENWL lines, line codes and service wiring. It retains unloaded laterals,
intermediate nodes and all four conductor potentials. R/C line primitives are
shared with model.py. The study interface supplies load and solar inputs,
terminal/phase assignments and the primary time series to test. Neither the
reduced matrices nor currents/voltages from the primary solver enter Newton.

At 5 kW per service and k=0, each annual scan selects the first extremum of
each metric. independent.csv covers the voltage and VUF maxima for both
plans and modes (2012/13, 30 min, source 1.02 pu) and the voltage maxima
for m=0, c=1 (2011/12, 60 min, sources 1.00 and 1.04 pu). The other extrema
are in independent_extra.csv. It also includes k=1, m=c=1 in 2010/11 and
k=8, m=0, c=1 in 2012/13 (both 30 min, source 1.02 pu). Layouts k=0,1
use the matched cohort, k=8 uses the year-specific cohort. Shared times
are solved once per configuration.
Time is indexed from zero. VUF is a fraction. Source tap and the fixed
Volt-VAR knee are separate parameters.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import argparse
import csv
from functools import lru_cache
from pathlib import Path
import re
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
COLS = ('peak_pu','vmin_pu','vuf_ratio','kva','phase_A','export_kw','service_A')
LIMITS = np.array([1e-7, 1e-7, 1e-7, 1e-5, 1e-5, 1e-5, 1e-5])
ROT = np.exp(2j*np.pi/3)


def raw_folder(net):
    net_no, fd_no = net.split('_')
    sub = ('Network_' if net_no == '14' else 'network_') + net_no
    return HERE/'grid'/'raw'/sub/('Feeder_' + fd_no)


def dss_edges(net):
    folder = raw_folder(net)
    codes = {}
    for line in (folder/'LineCode.txt').read_text(encoding='utf-8-sig').splitlines():
        if line.startswith('New LineCode.'):
            assert 'Units=km' in line and 'nphases=4' in line
            key = line.split()[1].split('.')[1]
        elif line.startswith('~ '):
            label, values = line[2:].split('=', 1)
            mat = np.fromstring(values.strip().strip('()').replace('|',' '),
                                sep=' ').reshape(4,4)
            if label == 'Rmatrix':
                codes[key] = mat.astype(complex)
            elif label == 'Xmatrix':
                codes[key] += 1j*mat
            else:
                assert label == 'Cmatrix' and not mat.any()
    rows = []
    for line in (folder/'Lines.txt').read_text(encoding='utf-8-sig').splitlines():
        if not line.startswith('New Line.'):
            continue
        data = dict(re.findall(r'(\w+)=(\S+)', line))
        assert data['Units']=='m' and data['phases']=='4'
        def bus(field):
            x = data[field].split('.')
            assert x[1:] == ['1','2','3','4']
            return 0 if x[0]=='sourcebus' else int(x[0])
        rows.append((bus('Bus1'), bus('Bus2'),
                     float(data['Length'])*codes[data['Linecode']]/1000.0))
    if not rows: raise ValueError(f'Missing lines for {net}')
    return rows


@lru_cache(None)
def stamp(net):
    """Assemble four-wire nodal admittance in SI units. Node 0 is the source."""
    if net in ('R','C'):
        from model import grid
        edges = [(i-1,j-1,z) for i,j,z in grid(net)]
    else:
        edges = dss_edges(net)
    i,j = np.array([(a,b) for a,b,z in edges]).T
    n = len(edges)
    assert np.array_equal(np.unique(np.r_[i,j]),np.arange(n+1))
    e = np.arange(n)
    inc = sp.coo_matrix((np.r_[np.ones(n),-np.ones(n)], (np.r_[e,e],np.r_[i,j])),
                        shape=(n,n+1))
    conn = sp.kron(inc,sp.eye(4),format='csr')
    ys = sp.block_diag(np.linalg.inv(np.array([z for a,b,z in edges])),format='csr')
    y = (conn.T @ ys @ conn).tocsr()
    return y,conn,ys


def original_buses(net, inputs):
    if net in ('R','C'):
        return np.asarray(inputs['b'],int)
    labels = inputs.get('buses')
    if labels is None:
        from grid.enwl import case
        labels = case(net)['buses']
    return np.array([int(labels[i]) for i in inputs['b']],int)


def check_services(net,buses,phase,k,m):
    """Check meter-bus coverage and phase labels against the unreduced DSS."""
    if net in ('R','C'):
        return
    raw = (raw_folder(net)/'Loads.txt').read_text(encoding='utf-8-sig')
    loads = [line for line in raw.splitlines() if line.startswith('New Load.')]
    wiring = {}
    for line in loads:
        field = re.search(r'Bus1=(\d+)\.([123])\.4\s',line)
        node,label = map(int,field.groups())
        wiring[node] = label-1
    if len(loads)!=len(wiring) or sorted(wiring)!=sorted(buses):
        raise ValueError(f'Unexpected service locations on {net}')
    native = np.array([wiring[b] for b in buses])
    if m:
        native = (-native)%3
    if (k%8==0 and not np.array_equal(phase,native)) or sorted(phase)!=sorted(native):
        raise ValueError(f'Unexpected phase assignment on {net}, k={k}, m={m}')


def snapshot(net, buses, phase, vbase, load, solar, ctrl, size, tap):
    """Rectangular Newton method on every non-source conductor potential."""
    y,conn,ys = stamp(net)
    g = y[4:,4:]
    free = conn[:,4:]
    count, n = len(phase), g.shape[0]
    assert min(buses)>0 and max(buses)*4<=n
    mag = vbase*tap
    knee = 1.02*vbase
    pv = size*solar
    source = mag*np.array([1,ROT.conjugate(),ROT,0])
    idx = np.arange(count)
    offs = 4*(buses-1)
    h = sp.csr_matrix((np.r_[np.ones(count),-np.ones(count)],
                       (np.r_[idx,idx],np.r_[offs+phase,offs+3])),shape=(count,n))
    ql = load*np.tan(np.arccos(.97))
    rated = 1.10*size
    qmax = np.sqrt(np.maximum(0.0,rated**2-pv**2))
    enabled = (solar > .05) & bool(ctrl)
    slope = .44*rated/(.06*vbase)

    def evaluate(z):
        u = source[phase] + h@z
        magnitude = np.abs(u)
        raw = (magnitude-knee)*slope
        q = np.where(enabled,np.minimum(np.clip(raw,0,.44*rated),qmax),0)
        power = 1000*(load-pv+1j*(ql+q))
        current = np.conj(power/u)
        # Form drops first to reduce cancellation on very short sections.
        f = free.T@(ys@(free@z))+h.T@current
        dq = np.where(enabled & (raw>0) & (raw<np.minimum(qmax,.44*rated)),slope,0)
        return f,u,current,dq,power,q

    z = np.zeros(n,complex)
    for steps in range(31):
        f,u,amps,dq,power,q = evaluate(z)
        err = np.abs(f).max()
        if err < 5e-9:
            break
        # dI = -I*conj(dU/U) - j*1000*dQ/conj(U), dQ in kvar.
        dqterm = -1j*1000*dq/(u.conj()*abs(u))
        dix = -amps/u.conj() + dqterm*u.real
        diy = 1j*amps/u.conj() + dqterm*u.imag
        jx = g+h.T@sp.diags(dix)@h
        jy = 1j*g+h.T@sp.diags(diy)@h
        jac = sp.bmat([[jx.real,jy.real],[jx.imag,jy.imag]],format='csc')
        delta = spsolve(jac,-np.r_[f.real,f.imag])
        update = delta[:n]+1j*delta[n:]
        for scale in (1.,.5,.25,.125,.0625):
            if np.max(np.abs(evaluate(z+scale*update)[0]))<err:
                break
        z += scale*update
    else:
        raise RuntimeError(('KCL failed',net,err))
    shift = np.r_[np.zeros(4,complex),z]
    # Compute source power from currents in the raw branches at the slack.
    drop = conn@shift
    branch_a = ys@drop
    supply_a = conn[:,:4].T@branch_a
    supply = np.vdot(supply_a,source)
    loss = np.vdot(branch_a,drop)
    balance = abs(supply-power.sum()-loss)
    un = shift.reshape(-1,4)[np.unique(buses)] + source
    vabc = un[:,:3]-un[:,3:4]
    pos = vabc@np.array([1,ROT,ROT.conjugate()])/3
    neg = vabc@np.array([1,ROT.conjugate(),ROT])/3
    out = np.array([abs(u).max()/vbase,abs(u).min()/vbase,
                    abs(neg/pos).max(),abs(supply)/1000,abs(supply_a[:3]).max(),
                    -supply.real/1000,abs(amps).max()])
    return out,err,balance,steps,q.sum()


def check_scan(net, k, m, year, minutes, tap, modes, core_metrics, size=5.):
    """Check unique extrema from each annual trace. Indices are zero-based."""
    from engine import make, series
    inp = make(net, k, m, year, minutes, tap)
    buses = original_buses(net,inp)
    phase = np.asarray(inp['p'],int)
    check_services(net,buses,phase,k,m)
    ntime = (366 if year==2011 else 365)*1440//minutes
    if inp['L'].shape != (ntime,len(buses)) or inp['solar'].shape != inp['L'].shape:
        raise ValueError('Expected a complete year of paired profiles')
    for c in modes:
        values = series(inp,c,size,np.arange(ntime))
        if values.shape != (ntime,len(COLS)) or not np.isfinite(values).all():
            raise ValueError('Invalid reference series')
        extreme = values.argmax(axis=0)
        extreme[1] = values[:,1].argmin()
        solved = {}
        for col,t in zip(COLS,extreme):
            if t not in solved:
                solved[t] = snapshot(net,buses,phase,inp['base'],inp['L'][t],
                                     inp['solar'][t],c,size,tap)
            check,err,balance,it,q_abs = solved[t]
            dif = abs(check-values[t])
            row = dict(net=net,k=k,m=m,c=c,year=year,minutes=minutes,tap=tap,
                       size=size,selection=col,t=t,nt=ntime,n=len(phase),steps=it,
                       kcl_A=err,balance_VA=balance,q_abs_kvar=q_abs)
            for key,val,ref,gap in zip(COLS,check,values[t],dif):
                row[key] = val
                row['ref_'+key] = ref
                row['abs_diff_'+key] = gap
            if not ((dif<LIMITS).all() and err<1e-7 and balance<1e-3):
                raise RuntimeError(('Independent verification failed',row))
            yield col in core_metrics,row


def report(path, rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='',encoding='utf-8') as fh:
        out = csv.DictWriter(fh,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    fields = ('net','k','m','c','year','minutes','tap','size','t')
    unique = {tuple(r[key] for key in fields) for r in rows}
    print(path.name,len(rows),'checks,',len(unique),'unique snapshots')
    for key in ['kcl_A','balance_VA']+['abs_diff_'+s for s in COLS]:
        print(key,max(r[key] for r in rows))
    return unique


def main():
    from engine import NETS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--networks',nargs='+',choices=NETS,default=NETS)
    parser.add_argument('--out',type=Path,default=HERE/'results'/'independent.csv')
    parser.add_argument('--extra-out',type=Path,default=HERE/'results'/'independent_extra.csv')
    opts = parser.parse_args()
    core,extra = [],[]
    # k, m, year starting in July, minutes, source pu, modes, core metrics
    scans = [(0,m,2012,30,1.02,(0,1),('peak_pu','vuf_ratio')) for m in (0,1)]
    scans += [(0,0,2011,60,tap,(1,),('peak_pu',)) for tap in (1.,1.04)]
    scans += [(1,1,2010,30,1.02,(1,),()),(8,0,2012,30,1.02,(1,),())]
    for net in opts.networks:
        for scan in scans:
            for primary,row in check_scan(net,*scan):
                (core if primary else extra).append(row)
        print(net,'complete',flush=True)
    if len(core)!=10*len(opts.networks) or len(extra)!=46*len(opts.networks):
        raise RuntimeError('Incomplete snapshot checks')
    primary = report(opts.out,core)
    other = report(opts.extra_out,extra)
    print('Total unique snapshots',len(primary|other))


if __name__=='__main__':
    main()
