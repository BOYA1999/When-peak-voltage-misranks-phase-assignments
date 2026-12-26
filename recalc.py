"""Run the numerical workflow in a disposable private copy."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ENV = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1",
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

def run(folder, script, *args):
    print(f"Running {folder}/{script}", flush=True)
    subprocess.run([sys.executable, "-B", script + ".py", *map(str, args)],
                   cwd=ROOT / folder, check=True, env=ENV)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "legacy", "extension"], nargs="?", default="all")
    parser.add_argument("jobs", type=int, nargs="?", default=4)
    opts = parser.parse_args()
    if not __debug__ or opts.jobs < 1:
        parser.error("Enable Python assertions and supply a positive worker count.")
    files = ["legacy/inputs/Building_1.csv", "legacy/grid/path_metrics.json",
             "extension/grid/strata.csv", "extension/profiles/pilot.json",
             "extension/profiles/matched.json", "legacy/profiles/ausgrid.npz",
             "legacy/profiles/replacement.npz"]
    files += [f"extension/profiles/au{y}.npz" for y in (2010, 2011, 2012)]
    if any(not (ROOT / f).is_file() for f in files):
        raise SystemExit("Restore the local inputs with restore_inputs.py first. See README.md.")
    if opts.stage == "extension" and not (ROOT / "legacy/results/external/CA_R.eng.csv").is_file():
        raise SystemExit("Run the legacy stage first.")
    if opts.stage in ("all", "legacy"):
        run("legacy", "replay", "--all")
        for script in ("six_capacity", "curve_review"):
            run("legacy", script, opts.jobs)
    if opts.stage in ("all", "extension"):
        for name in ("verify_grid", "screen", "check_paths", "strata"):
            run("extension/grid", name)
        for name in ("run", "sensitivity", "analyse", "paired", "disjoint", "check_sizes",
                     "source_test", "tolerance", "faults", "independent", "boundary",
                     "rating_review", "thermal_check", "matched_review", "verify_decisions"):
            args = []
            if name in ("run", "sensitivity", "disjoint", "check_sizes", "source_test", "thermal_check"):
                args.append(opts.jobs)
            if name == "rating_review":
                args.append("--flow")
            run("extension", name, *args)
        run("extension", "compare_limits", "--flow")
        run(".", "peak_margin")
        run(".", "ordering")
        run("extension", "enwl_current", "--flow", "--jobs", opts.jobs)
        run("extension", "field_scope", "--write")
        for name in ("restricted_test", "service_review", "voltage_review", "selection_checks"):
            run("extension", name, "--flow", "--jobs", opts.jobs)
    print("Completed", opts.stage)

if __name__ == "__main__":
    main()
