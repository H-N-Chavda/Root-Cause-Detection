# Root-Cause-Detection

Flare root-cause attribution for HPCL plant data: drum-wise PCA, the PC causal-discovery
algorithm on the drum principal components, T-squared monitoring and causation-based T-squared
decomposition to rank the drums behind each flare event.

The repository holds two separate things:

1. **The HPCL pipeline** (`drum_pca_pc/`, `unit_drum_grouping/`, `parallel_pc_experiment/`) -- the
   analysis behind the report and decks. It does **not** import `src/causal_bench`.
2. **`causal-bench`** (`src/causal_bench/`) -- a standalone, pip-installable library of causal-discovery
   algorithms. It is described in the second half of this file and is not used by the pipeline.

## Repository layout

```
Root-Cause-Detection/
  README.md, LICENSE, pyproject.toml, .gitignore
  unit_drum_grouping/       builds drum_tags.json and unit_drums.json (pipeline input)
  drum_pca_pc/              the main pipeline
    drum_pca_pc.ipynb         Steps 0-10, run top to bottom
    causal_t2.py              causation-based T2 decomposition (Step 9, imported by the notebook)
    outputs/                  results (CSV/JSON/PNG tracked; large binaries ignored, see below)
  parallel_pc_experiment/   PC vs parallel vs vectorized PC study; vectorized_pc.py is
                            imported by the pipeline notebook (Step 4). Has its own README.
  report/                   LaTeX report (main.tex, sections/, figs/), analysis/ scripts, working notes
  presentations/            week1 .. week11 decks, final/ (deck + build_deck.py)
  references/               literature, TA code (CodeByTA), earlier project reports
  src/causal_bench/         standalone algorithm library (see below)
  Dataset_HPCL/             raw plant data -- NOT in git, must be supplied locally
  t2/                       NOT in git: 1.6 GB per-unit T2 parquet copy read by report/analysis/baselines.py
```

## HPCL pipeline

**Input.** `Dataset_HPCL/` (about 1.5 GB, not in git) placed in the repository root or in a parent folder:
per-unit parquet folders, `FINAL_SHEETS.xlsx` and the flare event list. Ask the project owner for a copy.

**Run order** (from the repository root, inside a virtual environment):

1. `unit_drum_grouping/unit_drum_grouping.ipynb` -- writes `drum_tags.json` and `unit_drums.json`
   (both already committed, so this step only needs repeating if the tag sheets change).
2. `drum_pca_pc/drum_pca_pc.ipynb` -- run all cells, in order:
   Step 0-2 load, clean and remove flare windows; Step 3 drum-wise PCA; Step 4 PC on all drum PCs
   (uses `parallel_pc_experiment/vectorized_pc.py`); Step 5 graph figures; Step 6 moving-window T2;
   Step 7 flare detection, confusion matrices, sensitivity; Step 8 root-cause ranking; Step 9 diagnostic
   plots and the causation-based T2 decomposition (`causal_t2.py`); Step 10 analysis notes.
   Setting the environment variable `DRUM_PC_OUT` redirects all outputs.
3. Optional consumers of the outputs:
   `python report/analysis/baselines.py`, `python report/analysis/causal_figs.py`,
   `python presentations/final/build_deck.py` (and the `week10`/`week11` equivalents).

**Output.** Everything is written to `drum_pca_pc/outputs/`.

| Tracked in git | Ignored (on disk only) |
| --- | --- |
| summary and result CSVs/JSON (`pc_edges.csv`, `root_causes*.csv`, `confusion_matrix_*.csv`, `t2_index.csv`, ...), `flare_mask.parquet`, `graphs_json/`, `graphs_png/`, `autocorr_sweep/` | `outputs/t2/` (T2 parquets, ~1.6 GB), `outputs/checkpoints/`, `outputs/t2_plots/`, `outputs/Dk.npy` |

- `outputs/Dk.npy` is the PC input matrix (31,044 x 254). It is read by
  `presentations/week11/evidence/order_test.py` and has no producer in the repository.
- Root `t2/` is an earlier copy of `outputs/t2/` kept for the report baselines
  (`report/analysis/baselines.py` reads `t2/<unit>/*.parquet`).
- `Dataset_HPCL/`, `t2/`, `Dk.npy` and the other binaries are listed in `.gitignore`.

**Experiments and evidence.** `parallel_pc_experiment/README.md` explains the synthetic PC comparison.
`presentations/week11/evidence/` holds the logs and scripts behind the timing claims.

## causal-bench library

Reusable implementations of causal-discovery algorithms for continuous
process data. The package is algorithm code only: no datasets, no analysis
pipeline, no run harness.

### Algorithms

| Module | What it is |
| --- | --- |
| `algorithms/pc_manual.py` | PC (Peter-Clark), from scratch -- CI tests, skeleton, orientation |
| `algorithms/pc.py` | PC via tigramite |
| `algorithms/pcmci_plus.py` | PCMCI+ via tigramite |
| `algorithms/var_lingam.py` | VAR-LiNGAM via lingam |
| `algorithms/lste.py` | Lagged symbolic transfer entropy, built on tigramite's CMIknn |

All five sit behind the `CausalDiscoveryAlgorithm` interface in
`algorithms/base.py` and are looked up by name through `algorithms/registry.py`.

### Supporting modules

```
src/causal_bench/
  algorithms/     the five implementations, base class, registry
  graph/          CausalGraph representation, conversions, JSON io
  prior/          prior-knowledge YAML -> tigramite link_assumptions / lingam matrix
  scoring/        structural Hamming distance and related scores
  io/             dataset and ground-truth loaders
  eda/            exploratory analysis helpers (normality, copula, Hotelling)
  utils/logging.py
  paths.py        filesystem paths, overridable by CAUSAL_BENCH_* env vars
  metrics/        placeholder
```

## Install

Python 3.11+ (developed on 3.14).

```bash
python3 -m venv .venv
# lingam pins scipy<=1.13.1, which has no wheel for python 3.14. The pin is
# conservative -- both estimators fit and run against scipy 1.18.1 -- so lingam
# and its import-time extras go in without their own dependency resolution.
.venv/bin/pip install --no-deps lingam==1.13.0 graphviz semopy psy pygam autograd
.venv/bin/pip install -e ".[dev]"
```

## Use

```python
from causal_bench.algorithms import available, build

available()                       # the registered names
algo = build("pcmci_plus", tau_max=3)
result = algo.run(data, variable_names=names)
```

`data` is a `(n_samples, n_variables)` float array. `result.graph` is a
`CausalGraph`; `causal_bench.scoring` scores it against a ground-truth matrix.

## Lint and types

```bash
.venv/bin/ruff check src
.venv/bin/mypy
```
