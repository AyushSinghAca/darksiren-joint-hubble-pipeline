# Joint dark-siren H0 pipeline (strain + GLADE+ + GWTC-5.0 selection)

Developed by **Ayush Singh** as a summer internship project (2026) at the University of Cambridge
(Institute of Astronomy), under the supervision of
[Dr Will Handley](https://github.com/williamjameshandley/) ([handley-lab](https://github.com/handley-lab)).

Infers the Hubble constant H0 from gravitational-wave events, one event at a time:

```
log L(θ, H0) = log L_strain(θ)          raw strain, heterodyned likelihood (jim / ripple)
             + log dN/dθ(θ, H0)          population x galaxy catalogue (CHIMERA + pointwise_catalog.py)
             − log N_exp(H0)             selection effects (GWTC-5.0 injections, O1–O4b)
```

sampled with nested sampling (`blackjax.nss`, handley-lab fork) on one A100 per event.
Per-event H0 posteriors are then combined (`combine/`).

> **Status (Dec 2026): work in progress, private. The code runs end to end, but the H0
> values it gives are NOT trustworthy yet.** Two reasons, both in
> [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md):
>
> 1. **GLADE+ is too shallow for most events.** It holds ~21 M galaxies below z = 0.5 and
>    almost none above, and is already very incomplete well before that. Every event
>    after O2 is far enough away that, over most of the H0 prior, its host would have
>    to be at a redshift where GLADE+ has (almost) no galaxies. For those events the
>    catalogue cannot pin down H0, and the jump between "catalogue" and "no catalogue"
>    can bias it. **With GLADE+, O3/O4 events cannot predict H0.** (Issue 1.)
> 2. **The completeness model is broken** (fitted P_compl ≈ 0.97 at every redshift),
>    and it measures a flux-limited ratio rather than the true completeness. Every
>    result made so far used it. (Issue 0.)

## Layout

| Folder | What is in it |
|---|---|
| `pipeline/` | the pipeline itself: `run_ns.py` (entry point) runs `joint_pipeline_full.py` (builds the joint likelihood) and saves the posterior |
| `data_prep/` | 7 scripts that download and build everything in `data/` (see [`docs/DATA.md`](docs/DATA.md)) |
| `slurm/` | `submit_parallel_events.sh` = **the one command to run all events**; `submit_pipeline.sh` = one event |
| `combine/` | combine the per-event H0 posteriors (`combine_nuisance_free.py`), one-event summary |
| `diagnostics/` | 6 stand-alone checks (injections, galaxy term, completeness inputs, sky kernel) |
| `tests/` | `check_paths.py` (CPU, seconds), `check_requirements.py` (env vs requirements, seconds) and `gpu_sanity_test.sh` (GPU, ~2 min) |
| `env/` | exact package versions + install steps ([`env/INSTALL.md`](env/INSTALL.md)) |
| `docs/` | `DATA.md`, `HANDOFF.md` (how to run, Tursa notes), `KNOWN_ISSUES.md`, `CHANGELOG.md` |
| `data/`, `results*/`, `logs/` | local only, **not in git** (≈ 41 GB of data) |

## Quick start (Tursa)

Everything is run **from this top folder**.

```bash
source ~/hubble/miniforge3/etc/profile.d/conda.sh && conda activate dsgw   # see env/INSTALL.md
# data/ must exist: see docs/DATA.md (7 steps, login node)
python tests/check_paths.py                       # ALL PATHS OK
sbatch tests/gpu_sanity_test.sh                   # RESULT: PASS
sbatch --export=ALL,EVENT_NAME=GW150914,OUTPUT_DIR=results_test slurm/submit_pipeline.sh   # one event, ~1 h
bash slurm/submit_parallel_events.sh              # all 30 events -> results_final/
PYTHONPATH=pipeline python combine/combine_nuisance_free.py
```

Performance note: the galaxy term is summed on the GPU in chunks of `CHUNK_SIZE` = 400,000 galaxies,
tuned in Aug 2026 for Tursa's A100-40 GPUs with n_live = 500 (fastest size that fits in GPU memory).
Retune it if you change GPU, n_live or catalogue; it does not change the result.

Read [`CLAUDE.md`](CLAUDE.md) (whole process, start to end) and [`docs/HANDOFF.md`](docs/HANDOFF.md) before changing anything.

## Main software

jim (GW-JAX-Team, branch `injections_blackjax`), ripple, flowMC, blackjax (handley-lab
`nested_sampling`), CHIMERA (`chimera-gw` 2.0.0), anesthetic. Data: GWOSC strain, GLADE+
(Dálya et al. 2022), LVK GWTC-5.0 cumulative sensitivity estimates (Zenodo 19500052).
Exact versions: `env/requirements.txt`.
