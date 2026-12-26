"""Independent four-conductor nodal check of selected AC snapshots.

Run from the replay directory. The two solvers share line primitives, assignments
and profiles. No reduced line impedances, path matrices or starting voltages are
taken from the primary solver. All time indices in this file are zero-based.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

from pathlib import Path
import csv
import numpy as np
from scipy.optimize import root
from model import design, grid, profiles, simulate

VBASE = 400.0 / np.sqrt(3.0)
SOURCE = VBASE * 1.02 * np.array([1, np.exp(-2j*np.pi/3), np.exp(2j*np.pi/3), 0])


def admittance(net):
    """Stamp reciprocal four-wire primitives, including the source block."""
    edges = grid(net)
    n = max(max(i, j) for i, j, z in edges)
    y = np.zeros((4*n, 4*n), complex)
    branches = []
    for i, j, z in edges:
        a, b = slice(4*i-4, 4*i), slice(4*j-4, 4*j)
        g = np.linalg.inv(z)
        y[a, a] += g
        y[b, b] += g
        y[a, b] -= g
        y[b, a] -= g
        branches.append((a, b, g))
    return y, branches


def nodal_solve(y, branches, bus, phase, demand, pv, control):
    # Unknowns are rectangular conductor voltage deviations (volts) from
    # the flat balanced solution. This centering reduces cancellation in YV.
    h = np.zeros((len(bus), len(y)-4))
    h[np.arange(len(bus)), (bus-2)*4+phase] = 1
    h[np.arange(len(bus)), (bus-2)*4+3] = -1
    qload = demand * np.tan(np.arccos(0.97))
    qcap = np.sqrt(np.maximum(0, 5.5**2 - pv**2))
    yg = y[4:, 4:].copy()

    def demand_terms(d):
        service = SOURCE[phase] + h @ d
        droop = np.clip((np.abs(service)/VBASE - 1.02)/0.06, 0, 1)
        q = control * (pv > 0.25) * np.minimum(0.44 * 5.5 * droop, qcap)
        power = 1000 * (demand - pv + 1j*(qload + q))
        amps = np.conj(power/service)
        return service, q, power, amps

    def residual(x):
        d = x.view(np.complex128)
        amps = demand_terms(d)[3]
        return (yg @ d + h.T @ amps).view(float)

    solution = root(residual, np.zeros(2*len(yg)), method="hybr",
                    options={"xtol": 1e-11, "maxfev": 3000})
    d = solution.x.view(np.complex128)
    service, q, power, amps = demand_terms(d)
    err_a = np.abs(yg @ d + h.T @ amps).max()
    if not solution.success or not err_a < 1e-7:
        raise RuntimeError((solution.message, err_a))
    all_d = np.r_[np.zeros(4, complex), d]
    supply = np.vdot(y[:4] @ all_d, SOURCE)
    losses = 0j
    for a, b, g in branches:
        dv = all_d[a] - all_d[b]
        losses += np.vdot(g @ dv, dv)
    mismatch = abs(supply - power.sum() - losses)
    return service/VBASE, q, losses.real/1000, err_a, mismatch, solution.nfev


def main():
    load, solar = profiles()
    records = []
    for net in ("R", "C"):
        y, branches = admittance(net)
        for k in range(6):
            bus, phase0 = design(net, k)
            for mirror in (0, 1):
                phase = (-phase0) % 3 if mirror else phase0
                for control in (0, 1):
                    main_run = simulate(net, k, mirror=mirror, control=control)
                    vv = np.abs(main_run["v"])
                    selected = dict(maximum=vv.max(axis=1).argmax(),
                                    minimum=vv.min(axis=1).argmin(),
                                    noon=708, midnight=4392)
                    for label, t in selected.items():
                        u, q, loss, kcl, mis, nfev = nodal_solve(
                            y, branches, bus, phase, load[t], 5*solar[t], control)
                        records.append(dict(
                            net=net, k=k, mirror=mirror, control=control,
                            selection=label, hour_index=t,
                            phasor_error_pu=np.abs(u-main_run["v"][t]).max(),
                            magnitude_error_pu=np.abs(np.abs(u)-vv[t]).max(),
                            q_error_kvar=np.abs(q-main_run["q"][t]).max(),
                            loss_error_kw=abs(loss-main_run["loss"][t]),
                            kcl_error_A=kcl, balance_error_VA=mis, nfev=nfev))
    assert len(records) == 192
    path = Path("results/validation.csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)
    print(len(records), "converged checks")
    for key, limit in dict(phasor_error_pu=1e-7, magnitude_error_pu=1e-7,
                           q_error_kvar=1e-5, loss_error_kw=1e-5,
                           kcl_error_A=1e-7, balance_error_VA=1e-4).items():
        largest = max(row[key] for row in records)
        print(key, largest)
        assert largest < limit, (key, largest)


if __name__ == "__main__":
    main()
