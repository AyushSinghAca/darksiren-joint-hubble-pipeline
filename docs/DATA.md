# Data: what is in `data/` and how to rebuild it

`data/` is **not in git** (≈ 41 GB).
To rebuild it from nothing, run the 7 steps below **in this order, from the repo's top
folder, on a login node** (compute nodes have no internet). Each script's own header
says more.

```
data/
├── glade/        ≈ 7.9 GB   galaxy catalogue + completeness
├── strain/       ≈ 32 GB    events/<event>/{metadata.json, ref_params.json, H1/, L1/, V1/}
├── injections/   ≈ 1.1 GB   GWTC-5.0 injection file (selection function)
└── gw_bad_data/             strain files moved out by step 6 (empty now)
```

## The 7 steps

| # | Command | Makes | Used by |
|---|---|---|---|
| 1 | `python data_prep/download_glade.py` | `glade/GLADE+.txt` (raw catalogue; resumes if interrupted) | steps 2, 3 |
| 2 | `python data_prep/clean_glade.py` | `glade/glade_plus_clean.h5` — RA, Dec, z_helio, z_err, dist_flag; only rows with z_helio > 0 and z_err > 0 (22,635,115 galaxies) | **pipeline** (galaxy term) |
| 3 | `python data_prep/build_completeness_data.py` | `glade/glade_plus_with_mag.h5` (galaxies with a B magnitude), `glade/mag_limit.txt` (B-band limit, 19.29) | step 4 |
| 4 | `python data_prep/build_schechter_completeness.py` | `glade/schechter_completeness.npz` (completeness table + fitted sigmoid) | **pipeline** (P_compl, fR, p_bkg) — **broken, KNOWN_ISSUES 0** |
| 5 | `python data_prep/get_events.py --n-events 30` | `strain/events/<event>/` : `metadata.json`, `H1/ L1/ V1/*.hdf5` (4096 s, 16 kHz), `ref_params.json` | **pipeline** (strain, GPS, reference point) |
| 6 | `python data_prep/check_and_remove_bad.py` | asks y/N, then moves strain files with > 1 % NaN within ±2 s of the event to `gw_bad_data/` | — |
| 7 | `python data_prep/download_sensitivity.py` | `injections/mixture-semi_o1_o2-real_o3_o4a_o4b-cartesian_spins_20260410130052UTC-clipped.hdf` + LVK `.md`, MD5-checked | **pipeline** (selection function, N_inj) |

Notes:

- Step 2 was rewritten in Dec 2026 because the original August cleaning code was lost.
  It has not been compared row by row with the existing `glade_plus_clean.h5`; it
  refuses to run if that file already exists.
- Step 5 runs `download_gwtc.py` then `event_ref_params.py --prefetch`, and checks the
  result. It only knows the GWTC-1 / 2.1 / 3 catalogues, so **O4 events cannot be
  downloaded yet** (KNOWN_ISSUES 14). The 30 events on disk are O1–O3a
  (GW150914 … GW190620_030421).
- `ref_params.json`: GWOSC's published point estimates, each field labelled
  `published` / `derived` / `not_reported_*`. 29 of the 30 came from the GWOSC API v2,
  1 from the older eventapi (v1). These only seed the heterodyned likelihood; they are
  not priors.
- Redshifts used are heliocentric (`z_helio`), not CMB-frame (KNOWN_ISSUES 11).

## How the galaxy files depend on each other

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

Step 4 (completeness) is the main open problem: see `KNOWN_ISSUES.md`, issue 0.

## What each file in `data_prep/` is (all of them are needed)

| File | Role | Called by |
|---|---|---|
| `download_glade.py` | step 1: downloads GLADE+ | you |
| `clean_glade.py` | step 2: makes `glade_plus_clean.h5` (used by the pipeline) | you |
| `build_completeness_data.py` | step 3: makes `glade_plus_with_mag.h5` + `mag_limit.txt`; also holds the GLADE+ column names that `clean_glade.py` reads | you |
| `build_schechter_completeness.py` | step 4: makes `schechter_completeness.npz` (used by the pipeline; to be rewritten, KNOWN_ISSUES 0) | you |
| `get_events.py` | step 5: **the** command to download events | you |
| `download_gwtc.py` | strain files + `metadata.json` per event | `get_events.py` |
| `event_ref_params.py` | `ref_params.json` per event (online, `--prefetch`); its offline readers are **imported by the pipeline at every run** | `get_events.py`, `pipeline/joint_pipeline_full.py` |
| `check_and_remove_bad.py` | step 6: moves strain files with NaNs to `data/gw_bad_data/` (asks y/N) | you |
| `download_sensitivity.py` | step 7: the GWTC-5.0 injection file + LVK description, MD5-checked | you |

`__pycache__/` folders anywhere in the repo are Python's automatic cache (ignored by git, safe to
delete). Removed in the Dec 2026 clean-up: `z_from_dL_simple.py`, an unused function in
`event_ref_params.py`, and the polar-spin / JSON-registry parts of `download_sensitivity.py`
(see `CHANGELOG.md`).

## Checking the data

Verified 29 Dec 2026: rebuilding steps 3 and 4 from `GLADE+.txt` in a scratch folder reproduced
`mag_limit.txt` (19.29) and every array of `schechter_completeness.npz` exactly, including the
broken sigmoid (KNOWN_ISSUES 0) -- so the problem is in the method, not a one-off bad file.
Verified 29 Dec 2026: a fresh `python data_prep/get_events.py --events GW150914 --outdir /tmp/fresh_events`
reproduced `H1/`, `L1/` strain files, `metadata.json` and `ref_params.json` byte for byte.


```bash
python tests/check_paths.py        # every data/ path named in the code exists; 30 events found
python data_prep/event_ref_params.py --check-offline --auto-discover   # all 30 ref_params.json valid
python data_prep/download_sensitivity.py                               # re-checks the injection file's MD5
```
