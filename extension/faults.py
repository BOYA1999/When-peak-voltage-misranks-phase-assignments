"""Illustrative bolted phase-neutral source-current sensitivity, offline.

Run python -B faults.py from replay. No profiles or protective-device data
enter this screen.
"""
from contextlib import contextmanager
from unittest.mock import patch

import engine as eng
import numpy as np
import pandas as pd

ALLOCATIONS = (4., 5., 7.5)
RATINGS = (50, 63)
MULTIPLES = (5, 10)
ORIGINAL = ('R', 'C', '10_4', '17_2', '14_2', '1_2', '4_6')


@contextmanager
def layouts_only():
    # Exercise the actual placement generator and transfer-matrix construction.
    # There is no time index in the fault model. Supply only a shape-compatible
    # empty profile array with dummy indices while building the layouts.
    ids = np.arange(int(eng.N.sum()))
    empty = np.zeros((0, len(ids)))
    with patch.object(eng, 'panel', return_value=ids), \
         patch.object(eng, 'data', return_value=(empty, empty, ids)):
        yield


def loop_ohms(net):
    """Per-bus candidate phase-to-neutral loops using full conductor terms."""
    parent, Z, _, _, _, _, _ = eng.feeder(net)
    loops = np.zeros((len(parent), 3), dtype=complex)
    for b in range(1, len(parent)):
        q = Z[b]
        loops[b] = (loops[parent[b]] + np.diag(q)[:3] + q[3, 3]
                    - q[:3, 3] - q[3, :3])
    assert np.all(loops[1:].real > 0)
    return loops


def currents(z_line, phase_volts, n, allocation):
    # Effective series impedance referred to the LV phase-to-neutral circuit.
    kva = n * allocation
    base_ohm = 3 * phase_volts**2 / (1000 * kva)
    source = .04 * base_ohm * (1 + 4j) / np.sqrt(17.)
    z = source + 1.2 * z_line.real + 1j * z_line.imag
    return .95 * phase_volts / abs(z)


def collect():
    assert len(eng.NETS) == 18 and tuple(eng.NETS[:7]) == ORIGINAL
    rows = []
    max_difference = 0.
    with layouts_only():
        for net in eng.NETS:
            loops = loop_ohms(net)
            for k in range(16):
                for m in (0, 1):
                    d = eng.make(net, k, m)
                    base, b, p = d['base'], d['b'], d['p']
                    n = len(b)
                    # Independent check against the per-unit diagonal.
                    reference = np.diag(d['z']) * base**2 / 1000
                    error = abs(reference - loops[b, p]).max()
                    max_difference = max(error, max_difference)
                    assert error < 1.e-12
                    previous = 0.
                    for allocation in ALLOCATIONS:
                        all_i = currents(loops[b], base, n, allocation)
                        assigned = all_i[np.arange(n), p]
                        assert (assigned > previous).all()
                        previous = assigned
                        # Allow the least favourable phase independently at each
                        # service. This extra bound need not preserve phase counts.
                        minimum = all_i.min(axis=1)
                        weak = assigned.argmin()
                        for rating in RATINGS:
                            row = dict(net=net, k=k, m=m, n=n, T=allocation,
                                       transformer_kVA=n*allocation, In_A=rating,
                                       min_A=assigned.min(), min_multiple=assigned.min()/rating,
                                       weak_bus0=int(b[weak]), weak_phase='ABC'[p[weak]],
                                       anyphase_min_A=minimum.min())
                            for factor in MULTIPLES:
                                threshold = rating * factor
                                row[f'n{factor}'] = int((assigned < threshold).sum())
                                row[f'anyphase_n{factor}'] = int((minimum < threshold).sum())
                                assert row[f'n{factor}'] <= row[f'anyphase_n{factor}']
                            rows.append(row)
    df = pd.DataFrame(rows)
    assert len(df) == 18 * 16 * 2 * 3 * 2
    assert not df.duplicated(['net', 'k', 'm', 'T', 'In_A']).any()
    assert (df.n5 <= df.n10).all()
    print('Maximum direct-loop vs diagonal impedance difference (ohm):', max_difference)
    return df


if __name__ == '__main__':
    data = collect()
    data.to_csv(eng.OUT/'faults.csv', index=False)
    for (allocation, rating), g in data.groupby(['T', 'In_A']):
        print('T, In', allocation, rating)
        for factor in MULTIPLES:
            x = g[g[f'n{factor}'] > 0]
            print(factor, len(x), x.groupby('net')[f'n{factor}'].agg(['min','max','size']).T.to_dict())
    print(data[data.In_A == 50].groupby(['net','T']).min_A.min().unstack().round(2))
