# BCREA: Evolutionary Optimization of Robust Plan Subsets for Air-Defense SWTA

Code and analysis data for the paper *"Evolutionary Optimization of Robust Plan Subsets
for Air-Defense Sensor-Weapon-Target Assignment under Budgeted Capability Degradation"*
(Science China Information Sciences submission).

BCREA (Band-confined Coverage-driven Robustness-aware Evolutionary Algorithm) is an
evolutionary algorithm for constructing candidate pools and selecting plan subsets for
online switching. During search, environmental selection favors lower worst-case
degradation among candidates within a nominal tolerance band. Greedy subset selection
then constructs a subset from the final pool using RC, the worst-case value after the
best available plan is selected for each uncertainty realization. An independent
set-cover MILP computes the minimum subset size m* exactly for a given candidate pool,
enumerated uncertainty set U(Gamma, delta), and slack epsilon. The uncertainty set
contains 12 capability components (6 radar detection ranges and 6 launcher engagement
boundaries). Variation operators and the constructive decoder follow the
knowledge-guided SWTA literature (KCEA — cited as inspiration, experimental baseline,
and benchmark source). The reported measures are worst-case degradation Delta, RC, and
m*, with exact subset sizes computed by SciPy/HiGHS.

## Repository layout

| Directory | Contents |
|---|---|
| `core/` | SWTA model, constructive decoder (CPU + optional fused CUDA kernel), KCEA baseline implementation, scenario I/O, robustness metrics (`robust_metrics.py`) |
| `experiments/` | Method entry points (`run_*.py`), scenario generator, task-list generator (`make_tasks.py`), parallel local executor (`local_run.py`) |
| `analysis/` | Batch analysis (`analyze_v3*.py`) and table generation (`make_tables_v3.py`) |
| `figures/` | One script per paper figure (shared `style.py` / `io.py`) |
| `tests/` | Protocol, baseline-regression, and GPU-acceptance unit tests |
| `data/scenarios/` | 12 benchmark instances + 18 generated instances (with manifests and generation seeds) |
| `data/results/` | Processed results from the 5580 reported runs; they support every reported table and 7 of the 10 data figures alone. Raw run records are not included. |
| `data/tasks/` | Executable task lists (seeds and outputs explicit) + per-run manifest |
| `docs/` | `REPRODUCIBILITY.md` (batch composition, seeds, instance-label map), per-run switching table |

`v3` in file names refers to the locked experimental protocol version of the reported
batch (`20261013_v3`), not to a software release number.

## Installation

Python 3.11 with:

```
numpy  scipy  pandas  matplotlib
```

(`cupy-cuda12x` is optional: `core/decoder_gpu.py` provides a fused CUDA batch decoder
that is bit-identical to the CPU decoder and only changes speed. Everything runs on CPU
by default.)

```
pip install -r requirements.txt
```

## Quick checks

From the repository root:

```
PYTHONPATH=. python tests/test_v3_protocol.py     # 7/7 expected
PYTHONPATH=. python tests/test_baselines.py       # 3/3 expected
PYTHONPATH=. python tests/test_gpu_backend.py     # skips GPU checks without CUDA; raw-record check without raw pools
```

## Reproducing the paper's tables and figures

All reported tables and 7 of the 10 data figures are generated **from the distributed
processed results alone** (`data/results/`), with no raw records needed. The generated
LaTeX and figure files are local build outputs and are not tracked in this package:

```
# all paper tables -> paper/tables/*.tex and docs/tab_drill_per_run.tex
PYTHONPATH=. python analysis/make_tables_v3.py
# optional human-readable Markdown: add --markdown

# figures that read only the processed results
python figures/fig4_comparison.py      # Fig. 4  paired nominal-best and RC5 differences vs BCREA (band)
python figures/fig7_switching.py       # Fig. 5  switching versus re-optimization
python figures/figS1_grid.py           # Fig. S1
python figures/figS2_mstar.py          # Fig. S2
python figures/figS3_conv.py           # Fig. S3
python figures/figS4_mismatch.py       # Fig. S4
python figures/figS5_ident.py          # Fig. S6  switching with identification errors
```

PDF outputs land in `paper/figures/`. The paper numbers of the seven analysis-only
figures are Fig. 4, Fig. 5, Fig. S1--S4, and Fig. S6. Fig. 2, Fig. S5, and Fig. S7
(scripts `fig2_phenomenon.py`, `fig5_menu.py`, and `figS6_attrib.py`) read raw pools
or scans and therefore require the regenerated raw records below.

## Regenerating the raw records (optional)

The raw records (about 1.6 GB: 1800 pool `.npz`, 1800 scan `.json`, 1980 reopt `.npz`)
are not distributed here. To regenerate them end-to-end:

```
PYTHONPATH=. python experiments/make_tasks.py        # writes data/tasks/*
python experiments/local_run.py --taskfile data/tasks/tasks_20261013_v3_pools.txt  --out data/results/20261013_v3/pools
python experiments/local_run.py --taskfile data/tasks/tasks_20261013_v3_scans.txt  --out data/results/20261013_v3/scans
python experiments/local_run.py --taskfile data/tasks/tasks_20261013_v3_reopt_5seed.txt --out data/results/20261013_v3/reopt
PYTHONPATH=. python analysis/analyze_v3.py           # core metrics, resource bound, selected-plan nominal quality
PYTHONPATH=. python analysis/analyze_v3_menu_switch.py   # per-realization switching records
PYTHONPATH=. python analysis/analyze_v3_mstar.py     # exact minimum subset size, epsilon sensitivity, MILP gap check
PYTHONPATH=. python analysis/analyze_v3_ident.py     # identification-error replay
PYTHONPATH=. python analysis/analyze_v3_checks.py --stage pool      # attribution, held-out, greedy at m*, fixed-five spread
PYTHONPATH=. python analysis/analyze_v3_checks.py --stage instance  # instance-level sign tests
```

Seed values, budget conventions, and the instance-label map are documented in
`docs/REPRODUCIBILITY.md`.

## Reproducing one pool / one scan / one re-optimization

```
PYTHONPATH=. python core/kcea.py --scenario data/scenarios/tevc/Info_enemy_1.mat --seed 1 \
    --fes 9000x --selection matlab --out /tmp/nominal_i1_s01.npz
PYTHONPATH=. python experiments/run_pool_scan.py --scenario data/scenarios/tevc/Info_enemy_1.mat \
    --pool /tmp/nominal_i1_s01.npz --deltas 0.3 --gammas 2 --n-scen 60 --scen-seed 6000 --out /tmp/scan_i1.json
PYTHONPATH=. python experiments/run_corner_pool.py --scenario data/scenarios/tevc/Info_enemy_1.mat \
    --components 0,1 --seed 1 --fes 9000x --out /tmp/reopt_i1_c0c1.npz
```

The `/tmp/` output paths above are POSIX examples; on Windows substitute a writable
directory such as `out/` and create it first.

## Baselines

- `experiments/run_nsga2_pool.py` — bi-objective NSGA-II (nominal objective, worst-case
  degradation), including the elitism/dominance fixes documented in the paper.
- `experiments/run_sampled_wc.py` — sampled worst-case optimization (M=16 stratified
  realizations, seed 9101).
- `experiments/run_pessimistic_pool.py` — pessimistic re-solve baseline pool.
- `core/kcea.py` — the reference nominal multi-solution pool generator and nominal-method
  entry point.
- `tests/test_baselines.py` reproduces the baseline regression checks reported in the
  paper (3/3 expected).

## Budget convention

The paper convention is a common decode budget D = 9000·N per run; a scored BCREA
individual costs (K+1) = 9 decode evaluations (K = 8), and the sampled worst-case optimizer costs
(1+M) = 17. Legacy nominal-FE defaults are distinct from this common budget.
Details in `docs/REPRODUCIBILITY.md`.

## License

MIT — see `LICENSE`.
