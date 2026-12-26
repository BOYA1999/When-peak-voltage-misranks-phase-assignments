"""Repeat 1 kW selection in the restricted draw, excluding pilot households.

Run as a script with --flow after the annual reference and disjoint runs.
Without --flow, check the local tables. Aggregate household overlaps
are independently recoverable only with the local input mappings.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / 'results'
K = ['net', 'year', 'k']
METRICS = ['peak', 'vmin', 'vuf', 'kva', 'phase_A', 'export_kw', 'service_A']

def read(name):
    return pd.read_csv(OUT / (name + '.csv'))

def ref_pairs():
    return read('rating_reference_pairs').query('test == 1').set_index(K)

def memberships(s):
    return {(y, home) for (_, y, _), values in s.items() for home in values.split()}

def overlap(ids, table):
    base = read('resolution').query('m == 0 and c == 1').set_index(K)
    r = ref_pairs()
    rows = []
    for subset, keep, ref in [('eligible', table.eligible == 1, r),
                              ('wrong', table.loss_kW > 0, r[r.loss > 0])]:
        source = ids.loc[table.index[keep]]
        target = base.loc[ref.index, 'ids']
        x, y = memberships(source), memberships(target)
        hx, hy = {v[1] for v in x}, {v[1] for v in y}
        identical = len(set(source) & set(target))
        rows.append([subset, len(hx), len(hy), len(hx & hy), len(x), len(y), len(x & y), identical])
    return pd.DataFrame(rows, columns=['subset', 'homes', 'reference_homes', 'shared_homes',
        'home_years', 'reference_home_years', 'shared_home_years', 'identical_ordered_draws'])

def simulate(jobs):
    from concurrent.futures import ThreadPoolExecutor
    import engine as e
    import disjoint as dj
    assert e.metrics == METRICS and dj.ids and not set(dj.ids) & dj.old
    d = read('disjoint').query('minutes == 30')
    assert len(d) == 1056 and d.groupby(K).ids.nunique().eq(1).all()
    wide = d.set_index(K + ['m','c']).unstack(['m','c'])
    assert len(wide) == 264 and wide.pass0.notna().all().all()
    cap = wide.joint
    candidates = cap.notna().all(axis=1) & cap.max(axis=1).lt(8.) & wide.pass0.min(axis=1).eq(1)
    def measure(val, x):
        a = e.series(val, 1, x, np.arange(len(val['L'])))
        limits = e.limits(val, 'joint')
        fail = a > limits
        fail[:, 1] = a[:, 1] < limits[1]
        return a[:, 0].max(), fail.sum(axis=0)
    def one(key):
        net, year, k = key
        v = [e.make(net, k, m, year, 30, 1.02) for m in (0, 1)]
        expected = wide.ids[0,0].at[key]
        assert all(' '.join(map(str, a['ids'])) == expected for a in v)
        record = dict(zip(K, key))
        result = [measure(a, 1.) for a in v]
        for m, (peak, fail) in enumerate(result):
            record[f'peak{m}_pu'] = peak
            record[f'failed{m}'] = int(fail.sum())
        assert abs(result[0][0] - result[1][0]) >= 1e-8
        pick = int(result[0][0] > result[1][0])
        x = cap[1 - pick,1].at[key]
        loss = round((x - cap[pick,1].at[key]) * len(v[pick]['b']), 4)
        record.update(eligible=int(not any(f.any() for _, f in result)), pick=pick, loss_kW=max(0.,loss))
        if loss > 0.:
            for role, m in [('selected', pick), ('other', 1 - pick)]:
                peak, fail = measure(v[m], x)
                record[role + '_peak_pu'] = peak
                record.update({role + '_fail_' + metric: int(count) for metric, count in zip(METRICS, fail)})
                if role == 'other':
                    assert not fail.any() and abs(peak - wide.joint_peak[m,1].at[key]) < 1e-8
        return record
    keys = list(wide.index[candidates])
    original = e.panel
    e.panel = dj.alternate
    try:
        for year in [2010, 2011, 2012]:
            e.data(year, 30)
        rows = [one(keys[0])]
        with ThreadPoolExecutor(jobs) as pool:
            rows.extend(pool.map(one, keys[1:]))
    finally:
        e.panel = original
    table = pd.DataFrame({'n':wide.n[0,0], 'both_zero':wide.pass0.min(axis=1)})
    for m in (0,1):
        for c in (0,1):
            table[f'{("U","V")[c]}{m}'] = cap[m,c]
    table = table.join(pd.DataFrame(rows).set_index(K))
    table['eligible'] = table.eligible.fillna(0).astype(int)
    table['random_kW'] = (table.V0 - table.V1).abs().mul(table.n).div(2).where(table.eligible == 1).round(5)
    aggregates = overlap(wide.ids[0,0], table)
    table.reset_index().to_csv(OUT/'restricted_test.csv', index=False, float_format='%.14g')
    aggregates.to_csv(OUT/'restricted_overlap.csv', index=False)

def check():
    if not __debug__:
        raise SystemExit('Run with Python assertions enabled.')
    z = read('restricted_test').set_index(K)
    assert z.index.is_unique and len(z)==264
    assert z.groupby(level=['net','k']).size().eq(3).all() and len(z.groupby(level='net')) == 11
    assert not any('ids' in c for c in z)
    cap = z[['U0','U1','V0','V1']]
    valid = cap.notna().all(axis=1) & cap.max(axis=1).lt(8.)
    baseline = valid & z.both_zero.eq(1)
    assert baseline.equals(z.peak0_pu.notna()) and baseline.equals(z.peak1_pu.notna())
    assert z.eligible.eq(1).equals(baseline & z.failed0.eq(0) & z.failed1.eq(0))
    t = z[z.eligible.eq(1)].copy()
    assert t[['peak0_pu','peak1_pu']].max().max() <= 1.05
    assert (t.peak0_pu-t.peak1_pu).abs().min()>=1e-8
    assert ((t.peak0_pu>t.peak1_pu)==t.pick).all()
    chosen = t.V0.where(t.pick==0, t.V1)
    loss = ((t[['V0','V1']].max(axis=1)-chosen)*t.n).round(4)
    random = ((t.V0-t.V1).abs()*t.n/2).round(5)
    np.testing.assert_allclose(t.loss_kW,loss,atol=1e-8)
    np.testing.assert_allclose(t.random_kW,random,atol=1e-8)
    bad = t[loss>0]
    ov = read('restricted_overlap').set_index('subset')
    assert (ov.shared_homes<=ov.homes).all() and (ov.shared_home_years<=ov.home_years).all()
    print('Pairs, resolved, baseline, eligible, distinct:',len(z),valid.sum(),baseline.sum(),len(t),(t.V0!=t.V1).sum())
    print('Loss total, mean and random expectation (kW):',loss.sum(),loss.mean(),random.mean())
    print(bad[['V0','V1','pick','loss_kW','selected_fail_peak','selected_fail_export_kw']].to_string())
    print(ov.to_string())
    print('Losses and layouts:',len(bad),bad.groupby(level=['net','k']).ngroups)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--flow',action='store_true')
    parser.add_argument('--jobs',type=int,default=8)
    opt=parser.parse_args()
    if not __debug__ or opt.jobs<1:
        raise SystemExit('Enable assertions and use at least one worker.')
    if opt.flow:
        simulate(opt.jobs)
    check()
