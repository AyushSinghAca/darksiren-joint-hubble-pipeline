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

## What this work is

**The question.** Gravitational waves from merging black holes tell us how far away a merger is
(its luminosity distance), but not its redshift. If we knew the redshift too, distance vs redshift
would give the Hubble constant H0. For "dark sirens" (no light seen from the merger) the redshift
has to come from the galaxies that could have hosted it: the merger most likely happened in one of
the galaxies at the right place on the sky, and their redshifts, compared with the distance, carry
information about H0.

**What was built.** A pipeline that does this for each event **directly from the detector data**:

1. **The gravitational-wave part** reads the raw strain from the LIGO/Virgo detectors (GWOSC) and
   evaluates how well a waveform with given masses, spins, distance, sky position, ... matches the
   data (jim's heterodyned likelihood with the ripple waveform).
2. **The galaxy part** asks, for the sky position and redshift being tried, how many GLADE+ galaxies
   are there. It is evaluated point by point over the whole sky and all 22.6 million galaxies on the
   GPU (new code, `pipeline/pointwise_catalog.py`), with a completeness correction for galaxies the
   catalogue misses.
3. **The selection part** corrects for the fact that the detectors only see loud events, using the
   LVK's GWTC-5.0 detection simulations ("injections") for observing runs O1–O4b.
4. **Nested sampling** (`blackjax.nss`) explores all of this at once — 15 gravitational-wave
   parameters plus H0 — and gives the H0 posterior and the evidence for each event.
5. **Combining**: the per-event H0 posteriors are multiplied into one result
   (`combine/combine_nuisance_free.py`, the "nuisance-free" method suggested by the supervisor).

Cosmology, population models and the selection-function machinery come from CHIMERA
(Borghi et al.); the strain likelihood from jim; the sampler from the handley-lab fork of blackjax.
Joining them at the level of the raw strain, with a continuous full-sky galaxy term (no LIGO
skymaps, no sky pixels), is what this project adds.

**What was achieved (summer–Dec 2026).** The full chain runs end to end on Tursa A100 GPUs: data
download and preparation (`data_prep/`, reproducible byte for byte), one GPU job per event (~1 h
for GW150914), combination of events, tests and documentation. 30 events (O1–O3a) were run.

**What is not done yet.** The H0 values are not trustworthy, because of the galaxy catalogue — see
the Status box below and `docs/KNOWN_ISSUES.md`. Population parameters are fixed (only H0 is free).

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

## Suggested next step: test with a mock galaxy catalogue instead of GLADE+

Because GLADE+ is shallow and its completeness is not understood (Status box above), the real-data
H0 cannot yet tell us whether the method itself works. A cleaner first test is to replace GLADE+
with a **mock galaxy catalogue**, as the CHIMERA paper does (Borghi et al., arXiv:2312.05302: a mock
catalogue built from the MICE simulation, complete in a known redshift range). With a mock, the
true H0 and the true host galaxies are known and completeness is not an issue, so one can check
whether the pipeline recovers the right H0.

What this would need (not done yet; worth discussing with Will first):
- **The mock catalogue.** A MICE-based mock was already used here in Aug 2026 to validate the
  galaxy term (`diagnostics/validate_pointwise_catalog.py`, KNOWN_ISSUES 13). Check CHIMERA's
  documentation / `examples/` (https://github.com/CosmoStatGW/CHIMERA) or ask its authors whether
  it can be downloaded; it is not in this repo.
- **Mock GW events with strain.** This pipeline starts from detector strain, while CHIMERA's mock
  events are posterior samples. So signals from mock host galaxies (true H0 known) would have to be
  injected into simulated or real detector noise (e.g. with jim/ripple), then run as normal events.
- **Small code changes:** `joint_pipeline_full.py` reads `data/glade/glade_plus_clean.h5` and the
  GLADE+ completeness file; it would need to read the mock catalogue (RA, Dec, z, z_err) and a
  completeness that matches the mock instead.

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
| `docs/` | `DATA.md`, `KNOWN_ISSUES.md`, `CHANGELOG.md` |
| `data/`, `results*/`, `logs/` | local only, **not in git** (≈ 41 GB of data) |

## Quick start (Tursa)

Everything is run **from this top folder**.

```bash
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate dsgw   # see env/INSTALL.md
# data/ must exist: see docs/DATA.md (7 steps, login node)
python tests/check_paths.py                       # ALL PATHS OK
sbatch tests/gpu_sanity_test.sh                   # RESULT: PASS
sbatch --export=ALL,EVENT_NAME=GW150914,OUTPUT_DIR=results_test slurm/submit_pipeline.sh   # one event, ~1 h
bash slurm/submit_parallel_events.sh              # all 30 events -> results_final/
PYTHONPATH=pipeline python combine/combine_nuisance_free.py
```

Read [`CLAUDE.md`](CLAUDE.md) (whole process, start to end) before changing anything.

## Main software

jim (GW-JAX-Team, branch `injections_blackjax`), ripple, flowMC, blackjax (handley-lab
`nested_sampling`), CHIMERA (`chimera-gw` 2.0.0), anesthetic. Data: GWOSC strain, GLADE+
(Dálya et al. 2022), LVK GWTC-5.0 cumulative sensitivity estimates (Zenodo 19500052).
Exact versions: `env/requirements.txt`.
