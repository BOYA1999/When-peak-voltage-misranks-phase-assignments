"""Newton check of sampled grid boundaries. Run after run.py with python boundary.py.

At 30 min and 1.02 pu, select one case per feeder, control mode and
screen, preferring a positive uncensored endpoint. Among those, prefer
a joint limit strictly below the upper-only limit so the two screens
test distinct mechanisms. Choose the smallest (k, year, m) on ties.
A joint endpoint tied with the upper limit inherits its successor witness.
No feasible rating means that only the rejection at zero can be tested.
A ceiling endpoint has no successor on the study grid.

Repeat the full primary scan at each selected feasible rating. Verify the
snapshot of the largest relative constraint excess and the archived witness
at the next step with an unreduced ABCN Newton solve. This checks sampled
boundary decisions, not all intervals with the independent solver.
"""
from independent import (HERE, COLS, LIMITS, snapshot, check_services,
                         original_buses, report)
from engine import NETS, make, series
import numpy as np
import pandas as pd

NAMES = ('peak','vmin','vuf','kva','phase_A','export_kw','service_A')
SIGN = np.array([1.,-1.,1.,1.,1.,1.,1.])


def choose(group, screen):
    def order(r):
        x = r[screen]
        rank = (0 if 0<x<8 else 1 if x==0 else 2 if x==8 else 3)
        distinct = (screen=='joint' and x<r['upper'])
        return rank, not distinct, r['k'], r['year'], r['m']
    return min(group.to_dict('records'),key=order)


def step(x):
    if pd.isna(x):
        return -1
    value = round(x*100)
    assert 0<=value<=800 and abs(value/100.-x)<1e-10
    return value


def verify(r,screen):
    net,k,m,c,year = (r[s] for s in ('net','k','m','c','year'))
    d = make(net,k,m,year,30,1.02)
    phase = np.asarray(d['p'],int)
    buses = original_buses(net,d)
    check_services(net,buses,phase,k,m)
    base = d['base']
    n,nt = len(buses),len(d['L'])
    assert n==r['n'] and nt==r['nt'] and r['minutes']==30
    assert np.array_equal(np.array(r['ids'].split(),int),d['ids'])
    lim = np.array([1.05,.95,.02,5*n,5000*n/(3*base),3*n,50.])
    width = 1 if screen=='upper' else 7
    last = step(r[screen])

    def check(t,j,x,ref,role,origin):
        val,err,bal,it,q = snapshot(net,buses,phase,base,d['L'][t],
                                    d['solar'][t],c,x,1.02)
        dif = np.abs(val-ref)
        margin = (val-lim)*SIGN
        refmargin = (ref-lim)*SIGN
        row = dict(net=net,k=k,m=m,c=c,year=year,minutes=30,tap=1.02,
                   size=x,t=t,screen=screen,selection=role,origin=origin,
                   metric=NAMES[j],limit=lim[j],n=n,nt=nt,steps=it,
                   signed_excess=margin[j],primary_excess=refmargin[j],
                   normalized_excess=margin[j]/lim[j],kcl_A=err,
                   balance_VA=bal,q_abs_kvar=q)
        for name,a,b,g in zip(COLS,val,ref,dif):
            row[name] = a
            row['ref_'+name] = b
            row['abs_diff_'+name] = g
        passed = role in ('endpoint','ceiling')
        valid = (np.all(margin[:width]<=0) and np.all(refmargin[:width]<=0)
                 if passed else margin[j]>0 and refmargin[j]>0)
        if not (valid and j<width and (dif<LIMITS).all() and err<1e-7 and bal<1e-3):
            raise RuntimeError(('Newton boundary discrepancy',row))
        return row

    if last>=0:
        x = last/100.
        traces = series(d,c,x,np.arange(nt))
        envelope = traces.max(axis=0)
        envelope[1] = traces[:,1].min()
        archive = np.array([r[screen+'_'+s] for s in NAMES])
        if not (np.abs(envelope-archive)<LIMITS).all():
            raise RuntimeError(('Envelope discrepancy',net,k,m,c,year,screen))
        excess = ((traces-lim)*SIGN/lim)[:,:width]
        t,j = np.unravel_index(excess.argmax(),excess.shape)
        if not excess[t,j]<=0:
            raise RuntimeError('The selected rating fails its annual scan')
        role = 'ceiling' if last==800 else 'endpoint'
        yield check(t,j,x,traces[t],role,screen)
    if last<800:
        x = (last+1)/100.
        origin = screen
        if pd.isna(r.get(screen+'_next_time')):
            assert screen=='joint' and last==step(r['upper'])
            origin = 'upper'
        t = int(r[origin+'_next_time'])
        j = NAMES.index(r[origin+'_next_fail'])
        assert 0<=t<nt and t==r[origin+'_next_time']
        ref = series(d,c,x,np.array([t]))[0]
        role = 'zero_failed' if last<0 else 'next_failed'
        yield check(t,j,x,ref,role,origin)


def main():
    table = pd.read_csv(HERE/'results'/'runs.csv',float_precision='round_trip')
    half = table[table.minutes==30]
    ids = ['net','year','k','m','c']
    assert len(half)==len(NETS)*3*16*2*2 and not half.duplicated(ids).any()
    rows = []
    for net in NETS:
        for c in (0,1):
            block = half[(half.net==net) & (half.c==c)]
            assert len(block)==96
            for screen in ('upper','joint'):
                rows.extend(verify(choose(block,screen),screen))
        print(net,'complete',flush=True)
    audit = pd.DataFrame(rows)
    assert audit.groupby(['net','c','screen']).ngroups==4*len(NETS)
    report(HERE/'results'/'boundary.csv',rows)
    print(audit.groupby(['screen','selection','metric']).size())
    print('Closest signed margin, normalized',audit.normalized_excess.abs().min())


if __name__=='__main__':
    main()
