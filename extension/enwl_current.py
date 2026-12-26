"""Current requirements in the 16 British models, not equipment ratings.
Use --flow with restored input decks and meter profiles for physical replay.
Without --flow the stored tables are checked without external inputs.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import argparse
import pandas as pd
import numpy as np
import re
from functools import lru_cache

HOME=Path(__file__).resolve().parent
OUT=HOME/'results'
keys=['net','year','k','m','c']
def read(name):return pd.read_csv(OUT/(name+'.csv'))
def put(a,name):a.to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')
def solve(t):
    from thermal_check import sweep
    from engine import make,metrics
    d=make(t.net,t.k,t.m,t.year,30,1.02)
    results=[]
    assert t.minutes==30 and len(d['L'])==t.nt and len(d['b'])==t.n
    for screen in (['base'] if t.c==0 else [])+(['joint'] if pd.notna(t.joint) else []):
        x=0. if screen=='base' else t.joint
        p,when,e,it,retry=sweep(d['L'],d['solar'],d['b'],d['p'],float(x),t.c,
                            d['source'],d['base'],d['parent'],d['Z'])
        delta=np.abs(e-np.array([getattr(t,screen+'_'+v) for v in metrics]))
        assert (delta<np.array([1e-9,1e-9,1e-9,1e-6,1e-6,1e-6,1e-6])).all(),(t.net,screen,delta)
        assert np.isfinite(p).all() and (p>=0.).all()
        pk=p[:,:3].max();nu=p[:,3].max()
        out=dict(net=t.net,year=t.year,k=t.k,m=t.m,c=t.c if screen=='joint' else -1,
            screen=screen,zero_pass=t.pass0,x=x,intervals=t.nt,phase_A=pk,neutral_A=nu,
            source_phase_A=e[4],phase_segment=p[:,:3].argmax()//3+1,
            neutral_segment=p[:,3].argmax()+1,phase_gt_source=int(pk>e[4]+1e-6),
            neutral_gt_local=int(np.any(p[:,3]>p[:,:3].max(1)+1e-6)),
            neutral_gt_all=int(nu>pk+1e-6),peak_error_pu=delta[0],source_error_A=delta[4],retry=retry)
        results.append((out,p))
    return results
def run(jobs):
    from grid.enwl import case,CASES
    from engine import data,feeder
    base=HOME/'grid'/'raw'
    grids=[]
    for net,directory in CASES.items():
        line=(base/directory/'Lines.txt').read_text(encoding='utf8')
        code=(base/directory/'LineCode.txt').read_text(encoding='utf8')
        assert not re.search(r'\b(?:normamps|emergamps|ratings?|seasons)\s*=',line+'\n'+code,re.I)
        d=case(net)
        grids.append([net,len(re.findall(r'(?im)^new line\.',line)),len(d['buses'])-1,
                      sum(map(len,d['original_lines'])),len(d['zkm'])])
        feeder(net)
    for y in [2010,2011,2012]:data(y,30)
    g=pd.DataFrame(grids,columns=['net','line_objects','retained_runs','retained_sections','code_definitions'])
    r=read('resolution')
    r=r[r.net.isin(CASES)&((r.c==0)|r.joint.notna())].sort_values(keys)
    cases=list(r.itertuples(index=False))
    solve(cases[0])
    env={}; rows=[]
    with ThreadPoolExecutor(jobs) as pool:
        for i,a in enumerate(pool.map(solve,cases)):
            for rec,amps in a:
                rows.append(rec)
                k=rec['net'],rec['screen']
                env[k]=np.maximum(env.get(k,0),amps)
            if i%160==0:print('Plans',i,'of',len(cases),flush=True)
    v=pd.DataFrame(rows)
    agg=[]
    for (net,screen),p in sorted(env.items()):
        for j,vals in enumerate(p):
            agg.append((net,screen,j+1,*vals))
    e=pd.DataFrame(agg,columns=['net','screen','run','A_peak','B_peak','C_peak','N_peak'])
    put(e,'enwl_run_peaks')
    put(v,'enwl_cases')
    put(g,'enwl_inventory')
    put(summarize(v,g),'enwl_summary')
def summarize(v,g):
    records=[]
    for row in g.itertuples(index=False):
        s=v[v.net==row.net];a=s[s.screen=='base'];b=s[s.screen=='joint']
        records.append([row.net,row.retained_runs,len(a),a.phase_A.max(),a.neutral_A.max(),
            len(b),b.phase_A.max(),b.neutral_A.max(),b.phase_gt_source.sum(),
            b.neutral_gt_local.sum(),b.neutral_gt_all.sum()])
    return pd.DataFrame(records,columns=['net','runs','base','base_phase_A','base_neutral_A','joint','joint_phase_A',
        'joint_neutral_A','phase_above_source','neutral_above_local','neutral_above_all'])
def check():
    v=read('enwl_cases');e=read('enwl_run_peaks');g=read('enwl_inventory');w=read('enwl_summary')
    assert g.net.is_unique and (g.retained_runs>0).all()
    r=read('resolution')
    r=r[r.net.isin(g.net)]
    assert len(r)==3072 and not r.duplicated(keys).any()
    assert not v.duplicated(keys).any() and not e.duplicated(['net','screen','run']).any()
    for s in ['base','joint']:
        q=v[v.screen==s]
        src=r[r.c==0].assign(c=-1) if s=='base' else r[r.joint.notna()]
        assert len(src)==len(q)
        t=q.merge(src[keys+['nt','pass0','joint',s+'_phase_A']],on=keys,validate='1:1')
        assert len(t)==len(src) and (t.intervals==t.nt).all() and (t.zero_pass==t.pass0).all()
        np.testing.assert_allclose(t.x,0 if s=='base' else t.joint,atol=1e-10)
        np.testing.assert_allclose(t.source_phase_A,t[s+'_phase_A'],atol=1e-6,rtol=0)
        assert ((t.phase_A>t.source_phase_A+1e-6)==t.phase_gt_source).all()
        assert ((t.neutral_A>t.phase_A+1e-6)==t.neutral_gt_all).all()
        for n,a in q.groupby('net'):
            p=e[(e.net==n)&(e.screen==s)]
            assert set(p.run)==set(range(1,int(g.set_index('net').at[n,'retained_runs'])+1))
            np.testing.assert_allclose([p[['A_peak','B_peak','C_peak']].max().max(),p.N_peak.max()],
                [a.phase_A.max(),a.neutral_A.max()],rtol=0,atol=1e-7)
        print(s,'networks',q.net.nunique(),'intervals',q.intervals.sum(),'phase',q.phase_A.max(),
              'neutral',q.neutral_A.max(),'over head',q.phase_gt_source.sum(),'neutral > local',q.neutral_gt_local.sum(),
              'neutral > max',q.neutral_gt_all.sum())
    pd.testing.assert_frame_equal(w,summarize(v,g),check_dtype=False,rtol=1e-9,atol=1e-7)
    assert v.peak_error_pu.max()<1e-9 and v.source_error_A.max()<1e-6
    print('Maximum numerical differences:',v.peak_error_pu.max(),v.source_error_A.max(),'retries',v.retry.sum())
    print(w.to_string(index=False))
    print('PASS. Current records verified. No field ratings assumed.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable Python assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('--flow',action='store_true')
    parser.add_argument('--jobs',type=int,default=8)
    opts=parser.parse_args()
    if opts.flow:run(opts.jobs)
    check()
