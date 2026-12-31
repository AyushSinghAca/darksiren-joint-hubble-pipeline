# Changelog

Newest first. Record every change that could affect results, with the evidence.

## 2026-12-31 — CUDA libraries pinned in env/requirements.txt

A fresh install from requirements.txt had no nvidia-* CUDA libraries (found by a clean-install
test on another machine), so GPU jobs on a new account would fail. Pinned the 13 nvidia-*
packages at the versions of the working dsgw environment. No change to results.

## 2026-12-30 — repo made portable to other accounts; HANDOFF.md folded into the other docs

Slurm scripts take the conda path from `CONDA_SH` (default `~/miniforge3`); `validate_pointwise_catalog.py` takes `MICE_DATA_DIR`. Paths of the author's Tursa account removed
from all docs. `docs/HANDOFF.md` removed: run diagram, reference run and tests table moved to
`CLAUDE.md`, GLADE+ file chain to `docs/DATA.md`, completeness discussion to KNOWN_ISSUES 0.
No change to any computed result.

## 2026-12-29 — env/ snapshots removed

`env/dsgw_pip_freeze.txt` and `env/dsgw_env_full.yml` removed: they pointed to files on the
original Tursa account and could not be installed elsewhere. `env/requirements.txt` pins everything.

## 2026-12-29 — run_ns.py writes only the posterior file (no change to results)

Removed the `ns_results_*.pkl` and unweighted `ns_samples_*.csv` outputs (same samples as
`posteriors/<event>_posterior.pkl`; nothing read them; KNOWN_ISSUES 15). Run time, n_live and
chunk size are still printed in the job log. Sampling, likelihood and the saved posterior are
unchanged. Tested with a short run (see below in this entry once done).

## 2026-12-26 … 28 — repository clean-up for handover (no change to results)

Built this repo from the summer working folder on the author's Tursa account.
Goal: only the code that is used, clear descriptions, standard layout, data outside git.

**Layout.** Code split into `pipeline/ data_prep/ combine/ diagnostics/ slurm/ tests/ env/
docs/`; data copied into `data/{glade,strain,injections,gw_bad_data}` (41 GB, same file
list and sizes as the original) and all paths in the code pointed there. Everything runs
from the top folder.

**Removed (originals kept by the author):**
- `combine/combine_results.py` (superseded by `combine_nuisance_free.py`).
- `diagnostics/`: `check_pgal_discontinuity_at_boundary.py`, `check_completeness_range_vs_H0.py`
  (GW190503-only, covered by `check_full_H0_sweep_pgal.py`), `run_selection_ablation_batch.py`
  (pre-fR-fix numbers and prior).
- `pipeline/pointwise_catalog.py`: unused v1/unchunked functions (`shortlist_galaxies`,
  `p_gal_pointwise`, `_pad_galaxy_arrays`, `p_cat/p_gal_pointwise_chunked`, a stub);
  `p_cat_pointwise` kept for `validate_pointwise_catalog.py`. 521 → 150 lines.
- `pipeline/run_inj_correction.py`: the old day-count N_inj method (only the direct GPS
  count was used). 346 → 65 lines.
- `pipeline/posterior_utils.py`: unused `clip_to_prior_range`.
- `data_prep/download_sensitivity.py`: polar-spin download, HDF5 dump, run registry JSONs
  (nothing read them). 720 → 88 lines.
- `data_prep/event_ref_params.py`: unused `chirp_mass_and_eta`.

**Removed from data/ (not in git):** `injections/run_registry.json`,
`injections/sensitivity_metadata.json`, `strain/metadata/` (old events.csv etc.), `strain/skymaps/`
(one BAYESTAR skymap from the sky-patch era) — nothing in the code reads them.

**Changed (code):**
- `pipeline/joint_pipeline_full.py`: only the `from pointwise_catalog import ...` line
  (now imports the 3 names actually used); old strain/catalogue path constants removed
  earlier. Otherwise untouched.
- `combine/combine_nuisance_free.py`: also saves `combined_H0_nuisance_free.npz`.
- `data_prep/check_and_remove_bad.py`: bad files go to `data/gw_bad_data/`.
- `data_prep/event_ref_params.py`: two printed messages corrected.
- `data_prep/clean_glade.py`: new (original August code was lost).
- All descriptions/comments rewritten (no "see chat", no stale paths); checked by AST
  that the code of every kept function is identical.

**Evidence that results did not change:**
- `tests/gpu_sanity_test.sh` PASS after every step (log_prior −47.878231834190814,
  joint logL −9.584193515870872/…874).
- Full GW150914 run from the repo (job 449935): COMPLETED in 61 min, 0 tracebacks.
- Its saved posterior gives weighted mean H0 = 85.261022 before and after the
  `pipeline/` clean-up.
- `combine_nuisance_free.py` on the summer posteriors: identical output before and after
  (H0 = 108.16, log Z_AB = 4874.047).
- `download_sensitivity.py`: MD5 OK for both files; `event_ref_params.py --check-offline`: 30/30.

**Found during the clean-up (now in KNOWN_ISSUES):** broken completeness sigmoid (0),
fR uses table while P_compl uses sigmoid (0), H0 prior mismatch in combine (5),
O1–O3-only downloads (14), duplicate outputs (15).

## 2026-08-29 — completeness rebuilt
`schechter_completeness.npz` re-saved (16:05) with sigmoid fit — this is the broken fit
(KNOWN_ISSUES 0).

## 2026-08-28 — direct N_inj, smooth P_compl, normalised p_bkg
N_inj per run counted directly from the injection file by GPS time (sums exactly to
2,504,653 stored injections). P_compl from a sigmoid fit; p_bkg normalised (removed a ~12×
jump). Reliability floor in the completeness build. `results_final/` run (30 events).

## 2026-08-27 — fR normalised
fR divided by the unweighted volume integral (raw fR changed ~343× across the H0 prior and
biased H0 low).
