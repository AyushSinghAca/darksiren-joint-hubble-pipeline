# Handoff: how to run it, and what to know first

Written Dec 2026 at the end of the summer project, for whoever continues it.
Read `README.md` first, then this, then `KNOWN_ISSUES.md`.

## 1. Rules of the repo

- **Run everything from the repo's top folder.** Paths in the code are relative to it
  (`data/...`, `pipeline/...`).
- Scripts that import pipeline modules need `PYTHONPATH=pipeline` (and `:data_prep` for
  anything that builds the full likelihood). The Slurm scripts set this.
- `data/`, `results*/`, `logs/*` are not in git (`.gitignore`).
- After **any** change to `pipeline/` or `data_prep/event_ref_params.py`, run
  `sbatch tests/gpu_sanity_test.sh`. It must print `RESULT: PASS`, unless you meant to
  change the likelihood — then record the new reference numbers in the test and in
  `CHANGELOG.md`.

## 2. How a run works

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

Then: `PYTHONPATH=pipeline python combine/combine_nuisance_free.py` (default input
`results_final/posteriors`). It uses the nested-sampling weights (anesthetic) in a weighted
KDE per event, multiplies the "nuisance-free" per-event H0 likelihoods (method asked for by
the supervisor; margarine, Bevins, Handley et al.), and saves a plot and
`combined_H0_nuisance_free.npz` (grid, combined posterior, per-event densities and log Z).

Settings (environment variables for `run_ns.py`): `EVENT_NAME`, `OUTPUT_DIR`,
`N_LIVE` (500), `CHUNK_SIZE` (400000 galaxies per chunk; tuned in Aug 2026 on Tursa A100-40 GPUs with n_live = 500
as the fastest size that fits in GPU memory -- bigger chunks = fewer loop steps per likelihood call
but more GPU memory; retune if you change GPU type, n_live or catalogue size; does not change the
result). Fixed in `joint_pipeline_full.py`: H0 prior U(1, 200); M_c U(2, 100); d_L
power law 1–10000 Mpc; population (PLP mass, Madau–Dickinson rate, Ωm = 0.3065);
sky kernel 0.11°; fmin 20 Hz, fmax 1024 Hz, 4 s data, PSD from ±2048 s.

Reference run (Dec 2026, this repo): GW150914, one A100-40, **61 min**, 12,750 dead points,
weighted mean H0 = 85.26. In `results_test/` on Tursa.

## 3. Tests

| Test | Where | Time | Pass means |
|---|---|---|---|
| `python tests/check_paths.py` | login node | seconds | every Python file compiles, every `data/...` path exists, 30 events |
| `JAX_PLATFORMS=cpu python tests/check_requirements.py` | login node | seconds | installed packages match `env/requirements.txt` and cover every import (4 `DIFFERS` expected on Tursa, see `env/INSTALL.md`) |
| `sbatch tests/gpu_sanity_test.sh` | GPU | ~1.5 min | builds the full GW150914 likelihood and reproduces log_prior = −47.878231834190814, joint logL = −9.584193515870872 (last digit may vary on the GPU) |
| `sbatch --export=ALL,EVENT_NAME=GW150914 tests/trace_usage.sh` then `python tests/trace_usage.py --report results_trace/*/used_functions.json` | GPU | ~15–20 min | lists every repo function a real run calls (Dec 2026: all of pipeline/ except sanity_check, p_cat_pointwise, verify_weights_api) |
| `diagnostics/run_postfix_verification.py` | GPU | 30–60 min | short NS run (n_live = 100) end to end |
| full event (`submit_pipeline.sh`) | GPU | ~1 h | posterior saved, 0 tracebacks |

## 4. Tursa notes

- Account/group `dp429`. Partition `gpu-a100-40`, **`--qos=low`**: the standard GPU budget
  was 0 at the end of the project; `low` still runs (free). Normal QoS gives
  `AssocMaxGRESMinutesPerJob`.
- **Compute nodes have no internet.** Downloads (`data_prep/`), `pip install` and
  `event_ref_params.py --prefetch` only on a login node.
- Environment: `source ~/hubble/miniforge3/etc/profile.d/conda.sh && conda activate dsgw`.
  The Slurm script also unloads `cuda/12.3` and points `LD_LIBRARY_PATH` at the pip NVIDIA
  libraries — keep those lines.
- **`export CHIMERA_ENABLE_GPU=true` is essential.** Importing CHIMERA sets JAX's platform
  globally; without it *everything* (jim, blackjax) silently runs on the CPU. Warning
  sign in the log: `Loading CHIMERA. GPU acceleration: False`.
- Harmless messages:
  - on a login node: `cuInit(0) failed: Unknown CUDA error 303` (no GPU there; use
    `JAX_PLATFORMS=cpu` to silence it);
  - on GPU nodes: `Failed to make cuFFT batched plan` / `RET_CHECK` (appears in most past
    logs, including successful runs).
- No disk quota problems were seen (group uses ~26 TB).

## 5. Where the old material is on Tursa (not in this repo)

| Path | What |
|---|---|
| `~/hubble/darksiren/pipline/gw_data/` | the summer working folder; `results_final/` (30 events, 28–29 Aug), `results_parallel_*` — all made with the broken completeness (KNOWN_ISSUES 3) |
| `~/hubble/darksiren/pipline/gw_data_backup2/` | backup of the above; don't touch |
| `~/hubble/darksiren/pipline/OLD_CHIMERA_GPU_experiment_aug2026/` | early CHIMERA-on-GPU experiment; its `data/` holds the MICE mock needed by `diagnostics/validate_pointwise_catalog.py` |
| `~/hubble/repo/` | local clones of jim, ripple, flowMC, blackjax at the pinned commits |
| `~/*_backup/`, `~/diagnostics_removed/` | originals of files changed or removed in the Dec 2026 clean-up |

Summer combined result (for reference only, **invalid**, KNOWN_ISSUES 0/1): 30 events →
H0 = 108.16 (+11.40 / −10.09), log Z_AB = 4874.05.

## 6. The galaxy-catalogue chain and the completeness problem (READ THIS)

How the galaxy part of the likelihood gets its inputs (all scripts in `data_prep/`, run in order):

```
download_glade.py ──► data/glade/GLADE+.txt            raw GLADE+ catalogue (Dálya et al. 2022)
        │
        ├─► clean_glade.py ──► glade_plus_clean.h5      galaxies with RA, Dec, z_helio>0, z_err>0
        │                       └──► used DIRECTLY by the pipeline (p_cat, 22.6 M galaxies)
        │
        └─► build_completeness_data.py ──► glade_plus_with_mag.h5   galaxies that have a B magnitude
                                       └─► mag_limit.txt            assumed B-band limit, m_lim = 19.29
                    │
                    ▼
            build_schechter_completeness.py ──► schechter_completeness.npz
                                                └──► used by the pipeline: P_compl(z), fR, p_bkg
```

In the likelihood the galaxy term is `p_gal = fR·p_cat + (1 − P_compl)·p_bkg`: where the
catalogue is incomplete, the missing galaxies are replaced by a smooth background. So the
result depends directly on **how complete GLADE+ is at each redshift (and sky position)**.

**This is the main open problem, and it is not solved.** What was done: a single apparent
magnitude limit for the whole catalogue (m_lim = 19.29 in `mag_limit.txt`) was estimated
from GLADE+'s own number counts, and completeness was taken as observed / expected galaxies
(Schechter function) above that limit. This is not correct:

- In astronomy, completeness is normally measured from the **raw survey** (its flux limit,
  depth map and selection). GLADE+ is not a survey: it is a **compilation** of several
  catalogues (GWGC, HyperLEDA, 2MASS XSC, 2MPZ, WISExSCOS, SDSS-DR16Q) with different depths
  in different parts of the sky, so one m_lim for the whole sky is at best a rough average.
- Estimating m_lim from the catalogue itself and then comparing the catalogue with a model
  above that same limit gives completeness ≈ 1 almost by construction (KNOWN_ISSUES 0).
- On top of that, the fitted sigmoid in the `.npz` failed (P_compl ≈ 0.97 at every z).

**What the next person needs to decide** (read the literature and/or ask Will):
1. What definition of completeness the likelihood actually needs (fraction of all potential
   host galaxies above some luminosity cut, possibly luminosity-weighted), and
2. How to estimate it for a compiled catalogue like GLADE+ — e.g. a per-sky-pixel apparent
   magnitude threshold instead of one global m_lim.

Starting points: the GLADE+ paper (Dálya et al. 2022), which discusses its own completeness;
how `gwcosmo` (LVK GWTC-3 cosmology analysis; Gray et al.) handles GLADE+ with per-pixel
magnitude thresholds and an out-of-catalogue term; DarkSirensStat (Finke et al.); CHIMERA's
own `catalog/completeness.py` (Borghi et al.; its `mask_completeness` class). Then rebuild
only the last step (`build_schechter_completeness.py` or a replacement) — its inputs
(`glade_plus_with_mag.h5`, `GLADE+.txt`) are already in `data/glade/` — check fR, P_compl and
p_bkg use the same definition, and re-run all events. Details: KNOWN_ISSUES 0, 1, 2.

## 7. What to do first (suggested order)

0. Warm-up: read and clean up `pipeline/joint_pipeline_full.py` yourself (KNOWN_ISSUES 9), then
   run `sbatch tests/gpu_sanity_test.sh` (must PASS). It gets you into the code and the test loop.
1. Fix the completeness model (KNOWN_ISSUES 0): rebuild `schechter_completeness.npz`
   with a real completeness definition, check fR / P_compl / p_bkg use the same one.
2. Decide what to do about GLADE+ depth (KNOWN_ISSUES 1): restrict the catalogue term to
   nearby events, or use a deeper photo-z catalogue. Test on a mock with known H0.
3. Re-run all events, then combine. Only then look at H0 values.
4. Smaller items: z_err floor (10), CMB-frame redshifts (11), sky-kernel scan (6),
   selection-function checks (8), O4 events (14), refactor `joint_pipeline_full.py` (9).
