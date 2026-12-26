"""Service-current sensitivity of the 1 kW test, 50 A versus 63 A.

The only changed operating limit is the net service current. A 63 A service
scenario does not establish cable ampacity or protection coordination.
Use --flow after building factorial.csv and restoring the physical inputs.
Without --flow, check local simulation records without importing the model.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
K = ["net", "year", "k"]
METRICS = ["peak", "vmin", "vuf", "kva", "phase_A", "export_kw", "service_A"]
PARAMS = "tap == 1.02 and T == 5 and X == 3"
FILE = OUT / "service_review.csv"


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def limits(net, n, service):
    volts = (400.0 if net in ("R", "C") else 416.0) / np.sqrt(3.0)
    return np.array([1.05, 0.95, 0.02, 5*n, n*5000/(3*volts), 3*n, service])


def passes(t, prefix, service):
    cols = [prefix + field for field in METRICS]
    a = t[cols].to_numpy(float)
    b = np.array([limits(net, n, service) for net, n in zip(t.net, t.n)])
    assert np.isfinite(a).all() and (a[:, 0] >= a[:, 1]).all()
    ok = a <= b
    ok[:, 1] = a[:, 1] >= b[:, 1]
    return pd.Series(ok.all(axis=1), index=t.index)


def decisions(t):
    """The capacity gap is plan 1 minus 0. The peak gap is plan 0 minus 1."""
    delta = t.m0_peak - t.m1_peak
    gap = (t.joint1 - t.joint0).round(2)
    assert (abs(delta) >= 1e-8).all()  # Require unambiguous rankings.
    t = t.copy()
    t["pick"] = (delta > 0).astype(int)
    t["distinct"] = gap != 0
    t["loss_kW"] = ((abs(gap) - np.sign(delta)*gap) * t.n / 2).round(4)
    t["random_kW"] = (abs(gap) * t.n / 2).round(4)
    return t


def simulate(jobs):
    from concurrent.futures import ThreadPoolExecutor
    import engine as e
    assert e.metrics == METRICS
    raw = read("factorial").query(PARAMS + " and I == 63")
    w = raw.set_index(K + ["m", "c"]).unstack(["m", "c"])
    assert len(w) == 864 and len(raw) == 4*len(w)
    valid = w.joint.lt(8).all(axis=1) & w.pass0.eq(1).all(axis=1)
    candidates = w[valid]
    for net in candidates.index.get_level_values("net").unique():
        e.feeder(net)
    for year in (2010, 2011, 2012):
        e.data(year, 30)

    def one(key):
        net, year, k = key
        n = int(candidates.n[0, 1].at[key])
        row = dict(net=net, year=year, k=k, n=n)
        for m in (0, 1):
            d = e.make(net, k, m, year, 30, 1.02)
            bound = e.limits(d, "joint")
            bound[-1] = 63.0
            np.testing.assert_allclose(bound, limits(net, n, 63), atol=1e-10, rtol=0)
            idx = np.arange(len(d["L"]))
            annual = e.envelope(e.series(d, 1, 1.0, idx))
            assert not e.fail(annual, bound).any(), (key, m, annual)
            row["joint" + str(m)] = candidates.joint[m, 1].at[key]
            row.update({f"m{m}_{metric}": value for metric, value in zip(METRICS, annual)})
        return row

    keys = list(candidates.index)
    first = one(keys[0])
    with ThreadPoolExecutor(jobs) as pool:
        rows = [first, *pool.map(one, keys[1:])]
    t = pd.DataFrame(rows)
    old = read("rating_reference_pairs").query("test == 1").set_index(K)
    t["sample"] = np.where(t.set_index(K).index.isin(old.index), "retained", "added")
    return decisions(t)


def verify(t):
    assert not t.duplicated(K).any()
    assert not set(t.columns) & {"ids", "id"}
    for m in (0, 1):
        assert passes(t, f"m{m}_", 63).all()
        assert t[f"joint{m}"].between(1, 7.99).all()
        np.testing.assert_allclose(t[f"joint{m}"], t[f"joint{m}"].round(2), atol=1e-10, rtol=0)
    expected = decisions(t)
    for key in ("pick", "distinct", "loss_kW", "random_kW"):
        np.testing.assert_allclose(t[key], expected[key], atol=1e-8, rtol=0)

    # Independently check all 864 baseline pairs and both eligibility sets.
    z = read("resolution")
    assert len(z) == 3456 and not z.duplicated(K + ["m", "c"]).any()
    z["ok50"] = passes(z, "base_", 50)
    z["ok63"] = passes(z, "base_", 63)
    assert z.ok50.eq(z.pass0.astype(bool)).all()
    base = z.groupby(K)[["ok50", "ok63"]].all()
    assert len(base)*4 == len(z)
    assert (~base.ok50 | base.ok63).all()
    factors = read("factorial_pairs").query(PARAMS)
    a = t.set_index(K).sort_index()
    old = a[a["sample"] == "retained"]
    more = a[a["sample"] == "added"]
    for amps, group in [(50, old), (63, a)]:
        pairs = factors[factors.I == amps].set_index(K).sort_index()
        pd.testing.assert_index_equal(pairs.index, base.index)
        assert pairs.zero_ok.eq(base["ok" + str(amps)]).all()
        eligible = pairs.loc[pairs.zero_ok & pairs.ok]
        pd.testing.assert_index_equal(group.index, eligible.index)
        assert group.n.eq(eligible.n).all()
        np.testing.assert_allclose(group.joint1-group.joint0, eligible.gapV, atol=1e-8, rtol=0)
        np.testing.assert_allclose(group.random_kW, eligible.loss_random, atol=1e-8, rtol=0)

    # Compare the original sample against the 50 A service checks.
    r = read("rating_reference_pairs").query("test == 1").set_index(K).sort_index()
    pd.testing.assert_index_equal(old.index, r.index)
    np.testing.assert_allclose(old.m0_peak-old.m1_peak, r.peak_delta, atol=1e-10, rtol=0)
    assert old.pick.eq(r.pick).all() and r.passed.all()
    np.testing.assert_allclose(old.loss_kW, r.loss, atol=1e-8, rtol=0)
    for m in (0, 1):
        assert passes(old.reset_index(), f"m{m}_", 50).all()
        ref = z[(z.c == 1) & (z.m == m)].set_index(K).loc[old.index]
        np.testing.assert_allclose(old[f"joint{m}"], ref.joint, atol=1e-8, rtol=0)
    assert not base.loc[more.index, "ok50"].any()
    print("Sample, pairs, distinct, wrong, losses >=1 kW, total loss, mean loss, random mean (feeder kW)")
    for label, subset in [("Retained",old),("Added",more),("All 63 A",a)]:
        observed = (len(subset), subset.distinct.sum(), (subset.loss_kW > 0).sum(),
                    (subset.loss_kW >= 1).sum())
        print(label, *observed, f"{subset.loss_kW.sum():.2f}",
              f"{subset.loss_kW.mean():.6f}", f"{subset.random_kW.mean():.6f}", sep=", ")
    print("PASS. Checked service-current eligibility, limits and choices.")


def check():
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    verify(pd.read_csv(FILE))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.flow:
        results = simulate(args.jobs)
        verify(results)
        results.to_csv(FILE, index=False, float_format="%.15g")
    check()
