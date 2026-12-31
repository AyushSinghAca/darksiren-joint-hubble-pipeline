# CLAUDE.md — instructions for AI assistants (and humans) working on this repo

This file is read first by coding assistants (Claude Code, Codex, ...). It gives the whole
process from an empty account to the final H0 plot, the rules for changing code, and where
the open work is. More detail: `README.md`, `docs/DATA.md`,
`docs/KNOWN_ISSUES.md`, `env/INSTALL.md`.

## What this repo is

A joint dark-siren pipeline for the Hubble constant H0, run one GW event at a time:

```
log L(θ, H0) = log L_strain(θ)        raw GWOSC strain, heterodyned likelihood (jim + ripple)
             + log dN/dθ(θ, H0)        population × GLADE+ galaxy term (CHIMERA + pipeline/pointwise_catalog.py)
             − log N_exp(H0)           GW selection effects (LVK GWTC-5.0 injections, O1–O4b)
```

sampled with nested sampling (`blackjax.nss`, handley-lab fork) on one A100 GPU per event,
then the per-event H0 posteriors are combined (`combine/combine_nuisance_free.py`).
Developed on the Tursa HPC (DiRAC, Edinburgh). **The code runs end to end; the H0 values
are not yet valid** (see the last section).

## Rules (read before changing anything)

1. **Run everything from the repo's top folder.** All paths are relative to it.
   Scripts that import pipeline code need `PYTHONPATH=pipeline` (or `pipeline:data_prep`).
2. **Never commit data or results.** `data/` (~41 GB), `results*/`, `logs/*`, `*.h5`, `*.npz`,
   `*.pkl`, `*.png` are in `.gitignore` — keep it that way.
3. **After any change to `pipeline/` or `data_prep/event_ref_params.py`, run
   `sbatch tests/gpu_sanity_test.sh`; it must print `RESULT: PASS`** (log_prior
   −47.878231834190814, joint logL −9.584193515870872; the last digit may vary on a GPU).
   If you change the likelihood on purpose, update the reference numbers in the test and
   write the change, with evidence, in `docs/CHANGELOG.md`.
4. `pipeline/run_ns.py` loads `pipeline/joint_pipeline_full.py` with `exec(...)`, so that
   file runs as one script with global variables (it is not imported as a module).
5. **`export CHIMERA_ENABLE_GPU=true`** in any GPU job. Importing CHIMERA sets JAX's device
   globally; without it everything silently runs on the CPU (log line
   `Loading CHIMERA. GPU acceleration: False`). `slurm/submit_pipeline.sh` already does it.
6. **Compute nodes have no internet.** Downloads and `pip install` only on a login node.
7. Do not run the `data_prep/` build steps on an existing `data/` folder: steps 1, 3 and 4
   overwrite files (see step 2 below). Test changes in a scratch folder.

## The whole process, start to end

### 1. Environment (login node, once)

```bash
source ~/miniforge3/etc/profile.d/conda.sh                # your conda (Miniforge), see env/INSTALL.md
conda create -n dsgw python=3.11 -y
conda activate dsgw
pip install -r env/requirements.txt                       # exact versions and git commits
JAX_PLATFORMS=cpu python -c "import jax, jimgw, blackjax, CHIMERA, anesthetic; print(jax.__version__, hasattr(blackjax,'nss'))"
#   expect: 0.10.2 True
JAX_PLATFORMS=cpu python tests/check_requirements.py      # installed env vs requirements + code imports
```
Every new shell afterwards: `source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate dsgw`.
If conda is not in `~/miniforge3`, put `export CONDA_SH=<conda>/etc/profile.d/conda.sh` in `~/.bashrc`:
the Slurm scripts use it.
Pinned packages and why (jim branch `injections_blackjax`, handley-lab blackjax `v0.1.0-beta`):
`env/INSTALL.md`.

### 2. Data (login node, once; ~41 GB; only if `data/` is empty)

Run in this order from the top folder (details: `docs/DATA.md`):

| # | Command | Produces |
|---|---|---|
| 1 | `python data_prep/download_glade.py` | `data/glade/GLADE+.txt` (raw GLADE+ catalogue) |
| 2 | `python data_prep/clean_glade.py` | `data/glade/glade_plus_clean.h5` — galaxies used by the pipeline |
| 3 | `python data_prep/build_completeness_data.py` | `glade_plus_with_mag.h5`, `mag_limit.txt` (m_lim = 19.29) |
| 4 | `python data_prep/build_schechter_completeness.py` | `schechter_completeness.npz` — completeness used by the pipeline (**broken, issue 0**) |
| 5 | `python data_prep/get_events.py --n-events 30` | `data/strain/events/<event>/` : `H1/ L1/ V1/*.hdf5`, `metadata.json`, `ref_params.json` |
| 6 | `python data_prep/check_and_remove_bad.py` | asks y/N, moves strain files with NaNs to `data/gw_bad_data/` (interactive) |
| 7 | `python data_prep/download_sensitivity.py` | `data/injections/…cartesian_spins…clipped.hdf` (+ LVK `.md`), MD5-checked |

Only GWTC-1/2.1/3 events (O1–O3) can be downloaded (issue 14). Steps 2, 5 and 7 skip files
that already exist; steps 1, 3, 4 overwrite. Reproducibility was checked (29 Dec 2026): a fresh
GW150914 download and a rebuild of steps 3–4 gave byte-identical files.

### 3. Check that everything is in place

```bash
python tests/check_paths.py                                            # ALL PATHS OK, 30 events
python data_prep/event_ref_params.py --check-offline --auto-discover   # OK -- all 30 events ...
sbatch tests/gpu_sanity_test.sh                                        # then: grep RESULT logs/gpu_sanity_test_<jobid>.out
```

### 4. Run the pipeline (GPU, Slurm; partition gpu-a100-40, `--qos=low`, set in `slurm/submit_pipeline.sh`
— change partition, QoS or add `--account` there if your project needs it)

```bash
# one event (~1 h on an A100-40)
sbatch --export=ALL,EVENT_NAME=GW150914,OUTPUT_DIR=results_test slurm/submit_pipeline.sh

# the first N events (name order = time order), into results_final/
N_EVENTS=5 bash slurm/submit_parallel_events.sh

# all events (skips any event that already has a posterior in OUTPUT_DIR)
bash slurm/submit_parallel_events.sh                     # OUTPUT_DIR defaults to results_final
OUTPUT_DIR=results_myrun bash slurm/submit_parallel_events.sh
```
Monitor: `squeue -u $USER`; logs in `logs/pipeline_<jobid>.out` (steps) and `.err`
(nested-sampling progress bar). Harmless messages: `cuFFT batched plan` / `RET_CHECK` on GPU
nodes, `cuInit ... error 303` on login nodes.
Settings (env vars for `pipeline/run_ns.py`): `EVENT_NAME`, `OUTPUT_DIR`, `N_LIVE` (500),
`CHUNK_SIZE` (400000 galaxies per GPU loop step; tuned Aug 2026 for A100-40 + n_live 500 as the
fastest size that fits in memory; retune for other GPUs, n_live or catalogues; result unchanged). Fixed in `joint_pipeline_full.py`: H0 prior U(1, 200),
population model, sky kernel 0.11°, 4 s of data, 20–1024 Hz.

Output per event in `OUTPUT_DIR`:
`posteriors/<event>_posterior.pkl` only (used by combine; samples + logL + logL_birth so the
nested-sampling weights can be rebuilt). Run time and settings are in the job log.

**Important:** a re-run into the same `OUTPUT_DIR` skips finished events. After any change
to the likelihood (e.g. the completeness fix) use a new `OUTPUT_DIR` or delete the old one.

### 5. Combine the events and get the plot

```bash
PYTHONPATH=pipeline python combine/combine_nuisance_free.py            # reads results_final/posteriors
PYTHONPATH=pipeline python combine/combine_nuisance_free.py --posteriors-dir results_myrun/posteriors
```
Writes, in the folder you run it from: `combined_H0_nuisance_free.png` (every event alone +
the combined posterior) and `combined_H0_nuisance_free.npz` (grid, per-event densities and
log Z, combined posterior, median / 68 % range / peak). The method (nuisance-free / margarine,
Bevins, Handley et al.) uses the nested-sampling weights through anesthetic; it was asked for
by the supervisor. One event's summary: `combine/get_h0_summary.py` (see its header).
Copy a plot to your own computer: `scp tursa:<path>/combined_H0_nuisance_free.png .`

### 6. Extra checks and tools

| Script | What it is for |
|---|---|
| `diagnostics/check_full_H0_sweep_pgal.py` | galaxy term and its two parts over H0 = 1–200 for one event |
| `diagnostics/inspect_completeness_pieces.py` | inputs of the completeness model (for issue 0) |
| `diagnostics/measure_galaxy_clustering.py` | check of the sky-kernel width 0.11° (issue 6) |
| `diagnostics/compare_injection_data_by_run.py` | injection sets per observing run (issue 8) |
| `diagnostics/run_postfix_verification.py` | short end-to-end run, n_live = 100 |
| `diagnostics/validate_pointwise_catalog.py` | our p_cat vs CHIMERA's (needs CHIMERA's MICE mock data, issue 13) |
| `tests/trace_usage.sh` + `tests/trace_usage.py --report ...` | which repo functions a real run calls (Dec 2026: all of `pipeline/` except `sanity_check`, `p_cat_pointwise`, `verify_weights_api`) |

## How a run works

```
slurm/submit_parallel_events.sh        loops over data/strain/events/*/, skips events already done,
   └─ sbatch slurm/submit_pipeline.sh  one GPU job per event (EVENT_NAME, OUTPUT_DIR)
        └─ python pipeline/run_ns.py
             ├─ exec pipeline/joint_pipeline_full.py   strain + PSD, priors, ref point,
             │      selection function, GLADE+ (22.6 M galaxies on the GPU), completeness,
             │      joint_log_prior / joint_loglikelihood
             ├─ run_nested_sampling(n_live=500)        blackjax.nss, stops at logZ_live − logZ < −3
             └─ save  OUTPUT_DIR/posteriors/<event>_posterior.pkl   (the only output; used by combine/)
```

Reference run (Dec 2026, this repo): GW150914, one A100-40, **61 min**, 12,750 dead points,
weighted mean H0 = 85.26.

## Tests

| Test | Where | Time | Pass means |
|---|---|---|---|
| `python tests/check_paths.py` | login node | seconds | every Python file compiles, every `data/...` path exists, 30 events |
| `JAX_PLATFORMS=cpu python tests/check_requirements.py` | login node | seconds | installed packages match `env/requirements.txt` and cover every import (a fresh install should be all `ok`) |
| `sbatch tests/gpu_sanity_test.sh` | GPU | ~1.5 min | builds the full GW150914 likelihood and reproduces log_prior = −47.878231834190814, joint logL = −9.584193515870872 (last digit may vary on the GPU) |
| `sbatch --export=ALL,EVENT_NAME=GW150914 tests/trace_usage.sh` then `python tests/trace_usage.py --report results_trace/*/used_functions.json` | GPU | ~15–20 min | lists every repo function a real run calls (Dec 2026: all of pipeline/ except sanity_check, p_cat_pointwise, verify_weights_api) |
| `diagnostics/run_postfix_verification.py` | GPU | 30–60 min | short NS run (n_live = 100) end to end |
| full event (`submit_pipeline.sh`) | GPU | ~1 h | posterior saved, 0 tracebacks |

## Where things are

```
pipeline/     run_ns.py (entry) → joint_pipeline_full.py (likelihood) → pointwise_catalog.py (galaxy term),
              schechter_completeness_class.py (completeness), sensitivity_selector.py + run_inj_correction.py
              (selection), posterior_utils.py (save/load/combine)
data_prep/    the 7 data steps above (+ download_gwtc.py, event_ref_params.py used by get_events.py)
slurm/        submit_parallel_events.sh (all / first N events), submit_pipeline.sh (one event)
combine/      combine_nuisance_free.py (main), get_h0_summary.py
diagnostics/  stand-alone checks (table above)
tests/        check_paths.py, check_requirements.py, gpu_sanity_test.sh, trace_usage.{py,sh}
env/          requirements.txt, INSTALL.md
docs/         DATA.md, KNOWN_ISSUES.md, CHANGELOG.md
```

---

## Now your work starts: the known issues

Everything above works. **The science does not yet.** The open problems are written up, with
numbers and suggested fixes, in **`docs/KNOWN_ISSUES.md`** — read it before interpreting any H0
value or changing the likelihood. The main ones, in order:

- **Issue 1 — GLADE+ is too shallow.** ~21 M galaxies below z = 0.5 and almost none above, and
  already very incomplete well before that. For events after O2, most of the H0 prior needs host
  galaxies the catalogue does not have, so the galaxy term cannot constrain H0 and can bias it.
  **With GLADE+, O3/O4 events cannot predict H0.** Options: restrict the catalogue term to nearby
  events, or use a deeper photo-z catalogue; test on a mock with known H0.
- **Issue 0 — the completeness model is wrong.** One global magnitude limit (19.29) estimated from
  GLADE+ itself, completeness ≈ 1 by construction, and a failed sigmoid fit (P_compl ≈ 0.97 at every
  z) that is reproduced exactly on every rebuild. GLADE+ is a compilation of catalogues with different
  depths, so completeness has to be defined and estimated properly (per sky pixel?) — read the
  literature (GLADE+ paper, gwcosmo, DarkSirensStat, CHIMERA's mask_completeness) and ask Will.
  See the discussion under issue 0 in `docs/KNOWN_ISSUES.md`.
- **Issue 3 — no valid results yet.** Re-run all events after fixing 0 (and deciding on 1).
- **First, a warm-up (issue 9):** read `pipeline/joint_pipeline_full.py` and clean it up based on
  your own judgement (it still has development leftovers); `sbatch tests/gpu_sanity_test.sh` must still PASS.
- Then: only H0 is free, population fixed (4); post-hoc combination and a prior mismatch in
  combine, [20,140] vs [1,200] (5); sky-kernel width (6); reference-point accuracy (7); O1/O2 vs
  O3+ injections (8); tidying `joint_pipeline_full.py` (9); a peculiar-velocity floor for tiny z_err
  (10); CMB-frame redshifts (11); O4 events (14).

Suggested order of work and more ideas (mock-catalogue tests, comparing with LVK posteriors,
no-catalogue runs, neutron-star events): end of `docs/KNOWN_ISSUES.md` ("Further ideas") and
issues 1 (d) and 16.

When you fix one: change the code, pass `tests/gpu_sanity_test.sh` (or update its numbers on
purpose), re-run the affected events into a new `OUTPUT_DIR`, and move the issue to
`docs/CHANGELOG.md` with the date and the evidence.
