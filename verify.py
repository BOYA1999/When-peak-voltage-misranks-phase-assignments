"""Check the solver on synthetic inputs or compare locally generated tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["net", "year", "k"]

def smoke():
    from legacy.model import simulate, design
    for network in ("R", "C"):
        n = len(design(network, 0)[0])
        signal = np.linspace(0, 1, 9)[:, None]
        demand = signal * np.linspace(0.2, 0.6, n)[None, :]
        solar = signal * (1-signal) * np.ones((1, n))
        for mirror in (0, 1):
            for control in (0, 1):
                r = simulate(network, 0, mirror, control, cap=1., data=(demand, solar))
                assert r["v"].shape == demand.shape
                for field in ("v", "q", "loss"):
                    assert np.isfinite(r[field]).all()
                np.testing.assert_allclose(abs(r["v"][0]), 1.02, atol=1e-10, rtol=0)
                assert np.min(r["loss"]) >= -1e-9
                if not control:
                    assert not r["q"].any()
    print("PASS: synthetic power flows, no-load voltage and nonnegative losses.")

def tables():
    import peak_margin
    import ordering
    out = ROOT / "extension" / "results"
    def read(stem):
        file = out / (stem + ".csv")
        if not file.is_file():
            raise SystemExit("Run recalc.py all first. Missing local table: " + stem)
        return pd.read_csv(file)
    data = read("resolution").query("c==1")
    assert not data.duplicated(KEY + ["m"]).any()
    peak = read("probe_runs").query("kind=='probe' and c==1 and x==1")
    choices = read("rating_reference_pairs").query("test==1 and passed").set_index(KEY)
    joined = peak.merge(data[KEY+["m", "joint", "hourly"]], on=KEY+["m"],validate="1:1")
    joined = joined.merge(read("hourly_selector_peaks"), on=KEY+["m"],validate="1:1")
    joined = joined.set_index(KEY).loc[choices.index].reset_index()
    assert (joined.groupby(KEY).m.nunique()==2).all()
    for field, table, columns in [
        ("peak","matched_hour_1kw",["m","loss_1","hour_gap"]),
        ("peak60","hourly_selector_1kw",["m60","loss60","excess60"])
    ]:
        stored = read(table).set_index(KEY).sort_index()
        pick = joined.loc[joined.groupby(KEY)[field].idxmin()].set_index(KEY).sort_index()
        assert stored.index.equals(pick.index)
        pick["loss"] = ((joined.groupby(KEY).joint.max()-pick.joint)*pick.n).round(4)
        pick["excess"] = ((pick.hourly-pick.joint)*pick.n).round(4)
        np.testing.assert_allclose(pick[["m","loss","excess"]].values,stored[columns].values,rtol=0,atol=1e-8)
    recovered = peak_margin.summarize(peak_margin.recover(),write=False)
    pd.testing.assert_frame_equal(recovered,read("peak_margin"),check_dtype=False,atol=1e-8,rtol=0)
    ordering.prepare(write=False)
    print("PASS: paired assignment choices, capacity differences and time aggregation.")

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions for the checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true",help="Use synthetic inputs only")
    args = parser.parse_args()
    smoke() if args.smoke else tables()
