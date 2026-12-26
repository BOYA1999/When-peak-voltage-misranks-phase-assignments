"""Independent four-conductor checks for the additional experiments.

For ENWL, read the individual DSS lines and line codes directly, including
unoccupied laterals and all intermediate buses. The original R/C line
primitives are shared with model.py. Only demand, per-unit solar output, terminal
locations, phase labels and the comparison targets use the study interface.
No path reductions, implicit ground substitutions, primary solver currents or
warm starts enter the sparse Newton solution. All time indices are zero based.

After preparing the external result tables, run:
    python independent.py --sources CA AU HR
The three CSVs in results/ cover the fixed size, boundary checks for k=0,1,
and boundary checks for all uncensored strict joint reversals, respectively.
The reversal sample may overlap the fixed-layout sample.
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


def dss_edges(net):
    """Minimal parser specific to the five selected ENWL networks."""
    net_no, fd_no = net.split('_')
    sub = ('Network_' if net_no == '14' else 'network_') + net_no
    folder = HERE/'grid'/'raw'/sub/('Feeder_' + fd_no)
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
    assert rows, 'Expected a nonempty branch table'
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


def snapshot(net, buses, phase, vbase, load, pv, ctrl, size):
    """Rectangular Newton method on every non-source conductor potential."""
    y,conn,ys = stamp(net)
    g = y[4:,4:]
    count, n = len(phase), g.shape[0]
    assert min(buses)>0 and max(buses)*4<=n
    mag = vbase*1.02
    source = mag*np.array([1,ROT.conjugate(),ROT,0])
    idx = np.arange(count)
    offs = 4*(buses-1)
    h = sp.csr_matrix((np.r_[np.ones(count),-np.ones(count)],
                       (np.r_[idx,idx],np.r_[offs+phase,offs+3])),shape=(count,n))
    ql = load*np.tan(np.arccos(.97))
    rated = 1.10*size
    qmax = np.sqrt(np.maximum(0.0,rated**2-pv**2))
    enabled = (pv > .05*size) & bool(ctrl)
    slope = .44*rated/(.06*vbase)

    def evaluate(z):
        u = source[phase] + h@z
        magnitude = np.abs(u)
        raw = (magnitude-mag)*slope
        q = np.where(enabled,np.minimum(np.clip(raw,0,.44*rated),qmax),0)
        power = 1000*(load-pv+1j*(ql+q))
        current = np.conj(power/u)
        f = g@z+h.T@current
        dq = np.where(enabled & (raw>0) & (raw<np.minimum(qmax,.44*rated)),slope,0)
        return f,u,current,dq,power

    z = np.zeros(n,complex)
    for steps in range(31):
        f,u,amps,dq,power = evaluate(z)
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
    return out,err,balance,steps


def compare(inp,buses,c,size,t,reference,**details):
    check,err,balance,it = snapshot(
        inp['net'],buses,np.asarray(inp['p'],int),inp['base'],
        inp['L'][t],size*inp['solar'][t],c,size)
    dif = abs(check-reference)
    row = {k:inp[k] for k in ('source','net','k','m')}
    row.update(c=c,size=size,**details,t=t,steps=it,kcl_A=err,balance_VA=balance)
    for key,val,gap in zip(COLS,check,dif):
        row[key] = val
        row['abs_diff_'+key] = gap
    assert (dif<LIMITS).all() and err<1e-7 and balance<1e-3,row
    return row,check


def boundaries(inp,buses,c,record,screens=('upper','joint')):
    """Cross-check the most restrictive snapshot and next recorded witness.

    The primary algorithm is rerun on ALL times at the reported endpoint.
    Newton checks one snapshot per endpoint and one per rejected successor.
    If no point passes, check the rejection at zero. At the grid ceiling,
    there is no successor. A joint screen tied to the upper-only endpoint
    inherits that endpoint's violation at the next size.
    """
    from external import series
    n = len(buses)
    all_t = np.arange(len(inp['L']))
    names = ['peak','vmin','vuf','kva','phase_A','export_kw','service_A']
    limits = np.array([1.05,.95,.02,5*n,5000*n/(3*inp['base']),3*n,50.])
    direction = np.array([1,-1,1,1,1,1,1])
    assert len(all_t)==int(record['nt']) and n==int(record['n'])
    for screen in screens:
        last = int(round(float(record[screen])*100)) if record[screen] else -1
        width = 1 if screen=='upper' else 7
        if last>=0:
            size = last/100.
            traces = series(inp,c,size,all_t)
            mx = traces.max(0)
            mx[1] = traces[:,1].min()
            reference_value = np.array([float(record[screen+'_'+col]) for col in names])
            assert (abs(mx-reference_value)<LIMITS).all()
            slack = (traces/limits-1)*direction
            active = slack[:,:width]
            t,j = np.unravel_index(active.argmax(),active.shape)
            assert active[t,j]<=0
            role = 'ceiling' if last==800 else 'endpoint'
            row,ref = compare(inp,buses,c,size,t,traces[t],screen=screen,
                              selection=role,metric=names[j])
            row['signed_excess'] = (ref[j]-limits[j])*direction[j]
            assert row['signed_excess']<=0,row
            yield row
        if last<800:
            size = (last+1)/100.
            origin = screen if record.get(screen+'_next_time') else 'upper'
            t = int(float(record[origin+'_next_time']))
            j = names.index(record[origin+'_next_fail'])
            assert j<width
            role = 'zero_failed' if last<0 else 'next_failed'
            test = series(inp,c,size,np.array([t]))[0]
            assert (test[j]-limits[j])*direction[j]>0
            row,ref = compare(inp,buses,c,size,t,test,screen=screen,selection=role,
                              metric=names[j])
            row['signed_excess'] = (ref[j]-limits[j])*direction[j]
            assert row['signed_excess']>0,row
            yield row


def report(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='',encoding='utf-8') as fh:
        out = csv.DictWriter(fh,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print(path.name,len(rows),'checks,',len({(r['source'],r['net'],r['k'],r['m'],
               r['c'],r['size'],r['t']) for r in rows}),'unique snapshots')
    for key in ['kcl_A','balance_VA']+['abs_diff_'+s for s in COLS]:
        print(key,max(r[key] for r in rows))


def joint_reversals(records):
    """Return only uncensored strict sign switches, using integer grid steps."""
    for k in sorted(set(key[0] for key in records)):
        values = [records[k,m,c]['joint'] for c in (0,1) for m in (0,1)]
        if not all(values):
            continue
        a,b,u,v = [int(round(float(x)*100)) for x in values]
        if max(a,b,u,v)<800 and (a-b)*(u-v)<0:
            yield k


def main():
    from external import make,series,NETS,OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',nargs='+',default=['CA','AU','HR'])
    parser.add_argument('--networks',nargs='+',default=NETS)
    parser.add_argument('--out',type=Path,default=HERE/'results'/'independent.csv')
    parser.add_argument('--boundary-out',type=Path,
                        default=HERE/'results'/'independent_boundaries.csv')
    parser.add_argument('--reversal-out',type=Path,
                        default=HERE/'results'/'independent_reversals.csv')
    opts = parser.parse_args()
    rows,bounds,switches = [],[],[]
    for src in opts.sources:
        for net in opts.networks:
            with (OUT/(src+'_'+net+'.csv')).open(encoding='utf-8-sig') as fh:
                records = {(int(r['k']),int(r['m']),int(r['c'])):r
                           for r in csv.DictReader(fh)}
            for k in range(2):
                for m in (0,1):
                    inp = make(net,k,m,source=src)
                    buses = original_buses(net,inp)
                    for c in (0,1):
                        size = 5.
                        values = series(inp,c,size,np.arange(len(inp['L'])))
                        for label,t in [('peak',values[:,0].argmax()),
                                        ('vuf',values[:,2].argmax())]:
                            assert t==int(records[k,m,c]['t'+label])
                            row,_ = compare(inp,buses,c,size,t,values[t],selection=label)
                            rows.append(row)
                        bounds.extend(boundaries(inp,buses,c,records[k,m,c]))
            for k in joint_reversals(records):
                for m in (0,1):
                    inp = make(net,k,m,source=src)
                    buses = original_buses(net,inp)
                    for c in (0,1):
                        selected = list(boundaries(inp,buses,c,records[k,m,c],('joint',)))
                        assert [r['selection'] for r in selected]==['endpoint','next_failed']
                        switches.extend(selected)
            print(src,net,'complete',flush=True)
    assert len(rows)==16*len(opts.networks)*len(opts.sources)
    report(opts.out,rows)
    report(opts.boundary_out,bounds)
    if switches:
        report(opts.reversal_out,switches)


if __name__=='__main__':
    main()
