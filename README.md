# Phase assignment and rooftop photovoltaic hosting capacity

This repository contains the Python calculations for comparing phase assignments on low-voltage four-wire distribution networks. It covers input preparation, power flow, capacity searches, feasibility checks, paired comparisons and sensitivities to time resolution and operating assumptions.

The files in [ESM_2.zip](ESM_2.zip) are a standalone copy of this source tree. Choose a new extraction of that archive or a clean copy of the repository. Use a private working directory. The two copies do not need to be combined.

## Test the solver without external data

Run the following commands from the directory containing this README. Use a clean Python environment with assertions enabled. Select compatible releases of NumPy, pandas, SciPy and Numba. The dependency list is unpinned.

```sh
python integrity.py
python -m pip install -r requirements.txt
python verify.py --smoke
```

The first command verifies the distributed files with the Python standard library. The smoke test constructs synthetic demand and generation in memory and checks both phase assignments, both control modes, no-load voltage and network losses. It does not run an annual simulation.

## Prepare local inputs

Obtain the datasets from their providers under the applicable terms. The importer reads local files and verifies them against the input manifests. No third-party time series, network decks, household identifiers, allocation tables or computed results are distributed. Identifiers in the original data are used only during local computation to match households across records. Keep those inputs and all generated files private.

| Argument | Contents of the local directory |
| --- | --- |
| `--citylearn` | [CityLearn Challenge dataset](https://github.com/citylearn-project/CityLearn/tree/599a970669daf77f8409ce970aca79e9f03d9047/data/datasets/citylearn_challenge_2022_phase_all_plus_evs). Supply the 17 files named `Building_1.csv` through `Building_17.csv` directly under the directory. See [file manifest](legacy/inputs/manifest.json). |
| `--enwl` | [CSIRO four-wire networks](https://doi.org/10.25919/jaae-vc35). Use the [ENWL directory](https://github.com/frederikgeth/BMOPFDraftData/tree/1a15799397e9372bcad95fd738476934795014a8/test/data/ENWL), including its original `license.md` and the four files per feeder listed in [hashes.csv](extension/grid/hashes.csv). Preserve case, including `Network_14`. The pilot reuses part of this set. |
| `--ausgrid` | [Ausgrid solar home electricity records](https://doi.org/10.1080/14786451.2015.1100196). Supply annual CSV files named `2010.csv`, `2011.csv` and `2012.csv` by the starting year of the July to June period. Preserve all lines, including the original headers. See [source locations and checksums](extension/profiles/sources.json) and [provider terms](https://www.ausgrid.com.au/disclaimer). More than one input directory can follow this argument. |

Replace each example input path with a local directory. The last command performs a numerical check on the tables created by the replay.

```sh
python restore_inputs.py --citylearn /path/to/buildings --enwl /path/to/ENWL --ausgrid /path/to/annual_csv
python recalc.py all 4
python verify.py
```

## What the workflow does

- `restore_inputs.py` checks the local input files and reconstructs grid descriptors, yearly load and PV arrays, the pilot panel and the matched household pool. It selects the replacement by the eligibility rule in [the pilot notes](legacy/profiles/SOURCE.md).
- `python recalc.py legacy 4` performs the benchmark and pilot calculations. The `legacy` directory contains the benchmark model and its independent checks.
- `python recalc.py extension 4` runs the expanded study. It requires the previous stage in the same working directory. This stage computes paired capacities, compares control modes and tests alternative operating conditions. The final positional argument sets the worker count for the parallel tasks that accept it. Some tasks have fixed thread pools.
- `python recalc.py all 4` runs both stages sequentially. Full-year sweeps can be computationally intensive. Start from a fresh extraction when inputs or assumptions change to avoid reusing intermediate files.
- `python verify.py` recomputes assignment choices and loss and time-aggregation metrics from local tables in `extension/results`. It also checks the comparison by ordering and by voltage margin. It needs completed calculations. Error messages about missing tables indicate that the earlier stages have not finished.

The working directories `legacy/results` and `extension/results` contain locally generated numerical outputs. The code does not generate artwork. The network calculations use simulated voltages. Model checks do not establish field voltage accuracy or installed cable ampacities.

## Scope of the licence

The repository licence applies to the project code. External inputs have their own terms. Retain the upstream notices when using the data, including the [CityLearn notice](legacy/inputs/CITYLEARN_LICENSE), the ENWL licence file and the [cable impedance attribution](https://hdl.handle.net/2134/15544). See [network source notes](legacy/grid/GRID.md). Source URLs and checksums identify the required inputs. They do not grant permission to redistribute them.
