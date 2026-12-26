"""Check compact sweeps against independent full-path Newton solutions.

The reference solver rereads the frozen text, builds phase-neutral path
transfers and solves for the real and imaginary parts of service currents.
No reduced topology or sweep is used in the reference calculation.
"""
import csv
from pathlib import Path

import numpy as np

from enwl import CASES, case
from verify_grid import sweep

HERE = Path(__file__).resolve().parent


def records(base, file):
    for line in (base / file).read_text(encoding="utf8").splitlines():
        parts = line.partition("!")[0].split()
        if parts and parts[0].lower() == "new":
            yield parts[1], dict(p.split("=", 1) for p in parts[2:] if "=" in p)


def raw_solution(base, mode):
    source = next(d for label, d in records(base, "Master.dss") if label.startswith("Circuit."))
    vln = float(source["BasekV"]) * float(source["pu"]) * 1000 / np.sqrt(3)
    alpha = np.exp(2j * np.pi / 3)
    slack = vln * np.array([1, alpha**2, alpha, 0])
    codes = {}
    for line in (base / "LineCode.txt").read_text(encoding="utf8").splitlines():
        if line.startswith("New "):
            name = line.split()[1].split(".")[1]
            assert "Units=km" in line
            codes[name] = np.zeros((4, 4), complex)
        elif line.startswith("~ "):
            key, data = line[2:].split("=")
            mat = np.fromstring(data.strip("()").replace("|", " "), sep=" ").reshape(4, 4)
            if key == "Cmatrix":
                assert not mat.any()
            else:
                codes[name] += mat * {"Rmatrix": 1, "Xmatrix": 1j}[key]
    slot = {"sourcebus": 0}
    z = [np.zeros((4, 4), complex)]
    upstream = [-1]
    for _, d in records(base, "Lines.txt"):
        assert d["Units"] == "m"
        head, tail = (d[k].split(".")[0] for k in ("Bus1", "Bus2"))
        assert head in slot and tail not in slot
        slot[tail] = len(slot)
        upstream.append(slot[head])
        z.append(codes[d["Linecode"]] * (float(d["Length"]) * .001))
    z = np.asarray(z)
    loads = list(records(base, "Loads.txt"))
    count = len(loads)
    # A row of path selects the service's upstream branches.
    # T maps each load current onto its phase and its neutral return.
    path = np.zeros((count, len(slot)))
    T = np.zeros((count, 4))
    s = np.empty(count, complex)
    for k, (_, load) in enumerate(loads):
        bus, p, neutral = load["Bus1"].split(".")
        assert neutral == "4"
        e = slot[bus]
        while e:
            path[k, e] = 1
            e = upstream[e]
        pf = float(load["PF"])
        s[k] = 1000 * float(load["kW"]) * (1 + 1j * np.sqrt(1 / pf**2 - 1))
        if mode == "reverse":
            s[k] -= 2700
        T[k, (int(p) - 1 + int(mode == "reverse")) % 3] = 1
        T[k, 3] = -1
    # H[k,j] is the phase-neutral voltage change at k per unit current
    # at j. Only common upstream branches can contribute to this transfer.
    M = np.einsum("ke,kc->kec", path, T).reshape(count, -1)
    ZM = np.einsum("ecd,ked->kec", z, M.reshape(count, -1, 4))
    H = M @ ZM.reshape(count, -1).T
    u0 = T @ slack
    i = np.conj(s / u0)
    for step in range(20):
        u = u0 - H @ i
        f = u * i.conj() - s
        if abs(f).max() < 1e-9:
            break
        W = i.conj()[:, None] * H
        Dx, Dy = np.diag(u) - W, -1j * (np.diag(u) + W)
        jac = np.block([[Dx.real, Dy.real], [Dx.imag, Dy.imag]])
        delta = np.linalg.solve(jac, np.r_[f.real, f.imag])
        i -= delta[:count] + 1j * delta[count:]
    else:
        raise ValueError("Newton did not converge for " + str(base))
    current = (i @ M).reshape(-1, 4)
    drop = (z @ current[:, :, None])[:, :, 0]
    v = np.empty_like(current)
    v[0] = slack
    for k in range(1, len(slot)):
        v[k] = v[upstream[k]] - drop[k]
    current[0] = i @ T
    loss = np.vdot(current, drop)
    assert abs(np.vdot(current[0], slack) - s.sum() - loss) < 1e-6
    return slot, v, current, loss, step, abs(f).max()


def verify():
    rows = []
    for key, relative in CASES.items():
        compact = case(key)
        for mode in ("base", "reverse"):
            idx, v, i, loss, steps, residual = raw_solution(HERE / "raw" / relative, mode)
            common = [idx[bus] for bus in compact["buses"]]
            w, j, watts, _ = sweep(compact, mode)
            ev, ei, el = abs(v[common] - w).max(), abs(i[common] - j).max(), abs(loss - watts)
            assert ev < 1e-8 and ei < 1e-8 and el < 1e-7, (key, mode, ev, ei, el)
            rows.append(dict(feeder=key, test=mode, newton_steps=steps, max_service_residual_VA=residual,
                             max_err_V=ev, max_err_A=ei, loss_err_VA=el))
    with (HERE / "path_verification.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Raw-path Newton vs compact sweep:", len(rows), "checks.")
    print({k: max(r[k] for r in rows) for k in list(rows[0])[2:]})


if __name__ == "__main__":
    verify()
