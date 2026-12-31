# Known issues and open questions

Ordered by how much they matter. "Status" says what is actually known, not what is hoped.
If you fix something, move it to `CHANGELOG.md` with the date and the evidence.
Issue numbers are referred to from code comments — keep them; add new ones at the end.

## Read this first

- **The catalogue (GLADE+) ends at z ≈ 0.5 and is very incomplete well before that.
  For events after O2 (d_L ≳ 1 Gpc), most of the H0 prior asks for host galaxies that
  are not in the catalogue, so the galaxy term cannot constrain H0 there — and can
  bias it. This is a limit of the data, not a bug.** → issue 1
- **The completeness model used in every run so far is broken** (P_compl ≈ 0.97 at
  every redshift) and measures the wrong quantity. → issue 0
- So **no H0 value produced so far should be quoted.** → issue 3

---

## 0. BUG: the fitted completeness sigmoid is broken — P_compl ≈ 0.97 at every redshift

**Status: confirmed (Dec 2026). Not fixed. Affects every result on disk.**

`data/glade/schechter_completeness.npz` (built 29 Aug 2026 by
`data_prep/build_schechter_completeness.py`) stores the measured completeness table and a
fitted sigmoid. The table:

| z | 0.006 | 0.1 – 0.5 | ≥ 0.6 |
|---|---|---|---|
| measured completeness | 0.51 | 1.00 | 0.00 (forced: < 1 expected galaxy per bin) |

The fitted sigmoid is `z0 = 11,132,288`, `width = 3,120,412`, so
`P_compl(z) = 1/(1+exp((z−z0)/width)) = 0.9726` for **every** z in 0–1.5.
`pipeline/schechter_completeness_class.py` uses the sigmoid whenever it is present, so the
pipeline treats GLADE+ as ~97 % complete even at z > 0.6, where it is empty.

**Reproducible (checked 29 Dec 2026):** rebuilding from `GLADE+.txt` with the current scripts gives
this exact `.npz` again, bit for bit. Fixing it means changing the method, not re-running.

**Why the fit failed.** It uses only bins with `reliable_mask == True`; the bins where
completeness drops to 0 are exactly the unreliable ones, so the fit sees a flat ~1 and
runs off to z0 → ∞. `curve_fit` raised no error, so the warning branch never ran.

**Effect.** Beyond the catalogue edge, `p_gal = fR·p_cat + (1−P_compl)·p_bkg` should fall
back to the background term; instead the background gets ~3 % weight and `p_cat ≈ 0`, so
`p_gal` is ~30× too small there. Any H0 that puts the event beyond z ≈ 0.6 is penalised →
bias towards H0 values that keep the event inside the catalogue.

**The table also measures the wrong thing.** `rho_theo(z)` is the Schechter density of
galaxies **above the flux limit** (m_B = 19.29) at that z, and `m_lim` itself was
estimated from GLADE+'s own counts, so `rho_obs/rho_theo ≈ 1` up to z = 0.5 almost by
construction. The dark-siren likelihood needs the fraction of **all potential hosts**
(above a fixed faint cut L_cut, or luminosity-weighted) that are in the catalogue:

    P_compl(z) = ∫_{max(L_lim(z), L_cut)}^∞ φ(L) dL  /  ∫_{L_cut}^∞ φ(L) dL

(optionally × rho_obs/rho_theo). That falls steadily with z. Only the Schechter
parameters already in the script are needed.

**Also:** `fR()` integrates the binned **table**, while `P_compl()` uses the **sigmoid** —
two different completeness curves in one formula. Make them the same.

**What to do.** Rebuild the completeness with a documented L_cut; if a fit is still used,
give `curve_fit` bounds and check the fit reproduces the table; use one definition in
`fR`, `P_compl` and `p_bkg`; keep the old `.npz`; re-run all events.
Tools: `diagnostics/inspect_completeness_pieces.py`, `diagnostics/check_full_H0_sweep_pgal.py`.


**Why completeness is hard for GLADE+, and what has to be decided** (written at the end of the internship):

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

---

## 1. GLADE+ redshift depth — O3/O4 events cannot constrain H0

**Status: fundamental limitation of the catalogue. Not fixable in code.**

Galaxies in `data/glade/glade_plus_clean.h5` (22,635,115 in total) by redshift:

| Redshift | Galaxies |
|---|---|
| z < 0.5 | ~21,000,000 |
| 0.5 – 0.7 | ~4,300 |
| 0.7 – 1.0 | 159 |
| 1.0 – 1.3 | 99 |
| 1.3 – 2.0 | 79 |
| > 2.0 | 116 |

So the catalogue effectively **ends at z ≈ 0.5**, and it is far from complete before that
(a B-band limit of 19.3 at z ≈ 0.1 already keeps only galaxies brighter than roughly L*).

The pipeline measures d_L; the host redshift it needs depends on H0 (flat ΛCDM, Ωm = 0.3065):

| Event d_L | z at H0 = 40 | 70 | 140 | 200 |
|---|---|---|---|---|
| 440 Mpc (GW150914-like) | 0.056 | 0.096 | 0.18 | 0.25 |
| 1000 Mpc (typical O2/O3) | 0.12 | 0.20 | 0.37 | 0.51 |
| 2840 Mpc (typical O3/O4) | 0.31 | 0.50 | 0.89 | 1.19 |

With the H0 prior 1–200: for a 1 Gpc event the top of the prior already needs galaxies
at z ≈ 0.5; for a ~3 Gpc event **every H0 above ≈ 70 asks for galaxies the catalogue does
not have.**

**Why this is worse than "no information".** Inside the catalogue `p_gal` is dominated
by `fR·p_cat`, outside by `(1−P_compl)·p_bkg`. The two have different shapes in H0, so
the posterior can see a **step where the event's redshift crosses the catalogue edge** —
a preference, i.e. a bias, rather than a flat contribution. Hypothesis (not proven):
this drives e.g. GW190503_185404's tight high posterior (median H0 ≈ 134.5) and the
low-H0 skew of several O3a events.

**Options.** (a) Use the catalogue only for events whose implied z stays well inside the
complete region over the whole H0 prior; treat the rest as spectral sirens (background
only) or drop them. (b) Use a deeper photo-z catalogue (e.g. DESI Legacy Surveys photo-z);
`pointwise_catalog.py` already uses per-galaxy z_err. (c) Narrowing the H0 prior only
hides the problem. Whatever you choose, **test on a mock** catalogue cut at z = 0.5 with
known H0.

**(d) Suggested next step: test the method on a mock galaxy catalogue instead of GLADE+.**
Because GLADE+ is shallow and its completeness is not understood (issue 0), the real-data H0 cannot
tell whether the method itself works. The CHIMERA paper (Borghi et al., arXiv:2312.05302) tests on a
mock catalogue built from the MICE simulation, complete in a known redshift range. With a mock the
true H0 and the true hosts are known and completeness is not an issue, so one can check whether this
pipeline recovers the right H0. Not done yet; worth discussing with Will first. It needs:
- **The mock catalogue.** A MICE-based mock was already used here in Aug 2026 to validate the galaxy
  term (`diagnostics/validate_pointwise_catalog.py`, issue 13), but it is not in this repo. Check
  CHIMERA's documentation / `examples/` (https://github.com/CosmoStatGW/CHIMERA) or ask its authors
  whether it can be downloaded (not confirmed).
- **Mock GW events with strain.** This pipeline starts from detector strain, while CHIMERA's mock
  events are posterior samples. Signals from mock host galaxies (true H0 known) would have to be
  injected into simulated or real detector noise (e.g. with jim/ripple) and then run as normal events.
- **Small code changes.** `joint_pipeline_full.py` reads `data/glade/glade_plus_clean.h5` and the
  GLADE+ completeness file; it would need to read the mock catalogue (RA, Dec, z, z_err) and a
  completeness that matches the mock instead. Also set **Ωm to the mock's value** (MICE: Ωm = 0.25,
  H0 = 70); the pipeline fixes Ωm = 0.3065, and that mismatch alone would shift H0.

Recommended order: (1) one mock event with a complete mock catalogue — does the posterior contain the
true H0? (2) 10–30 mock events, combined — the result should sit on the true H0 and get narrower as
events are added; a drift means a bias in the method. (3) make the mock incomplete on purpose (a
magnitude cut, or a cut at z ≈ 0.5 like GLADE+) — this tests the completeness treatment (issue 0).
(4) only then real events with GLADE+.

## 2. Completeness model and the catalogue-edge jump

**Status: partly fixed, not re-validated on real events.**

- Before 27 Aug 2026 `fR` was a raw volume integral (~343× change across the H0 prior,
  strong low-H0 bias). Now normalised (`fR(normalized=True)`).
- `p_bkg` had a ~12× jump at the completeness edge; now normalised the same way, and
  `P_compl` is a smooth sigmoid instead of a hard cut (but see issue 0).
- **Open:** whether the remaining catalogue/background shape difference (issue 1)
  biases H0 — run `diagnostics/check_full_H0_sweep_pgal.py` for a distant event.
- **Open:** completeness is B-band only, all galaxies equal weight (no luminosity
  weighting).
- **Open:** the reliability floor (< 1 expected galaxy → completeness 0) is arbitrary.

## 3. No valid results yet

- No result was made with a correct completeness model (issue 0).
- The summer runs (Aug 2026: first 7 O1/O2 events, then all 30; n_live = 500, CHUNK_SIZE = 400000)
  were all made with the broken completeness model. The summer combined result from 30 events,
  H0 = 108.16 (+11.40 / −10.09), is therefore not valid.
- `combined_H0_parallel.png` (peak near H0 ≈ 24) predates the fR fix — ignore.
- The summer LaTeX reports describe fR as unresolved and a joint multi-event sampler that
  was never used; the code in this repo is the reference.
- `results_test/` (Dec 2026, GW150914, repo test run) only proves the code runs.

## 4. Only H0 is free

Population parameters are fixed in `joint_pipeline_full.py` (PLP `m_low=5.1, m_high=87,
lambda_peak=0.039, alpha=3.4, beta=1.1, delta_m=4.8, mu_g=34, sigma_g=3.6`;
Madau–Dickinson `(2.7, 3.0, 2.0)`; Ωm = 0.3065). Six of the nine mass values were checked
against GWTC-3, three were not. Wrong fixed values bias H0. Freeing them needs a joint
multi-event sampler, which does not exist.

## 5. Multi-event combination is post hoc

Each event is sampled on its own, with its own N_exp(H0); per-event H0 posteriors are
combined afterwards (`combine/combine_nuisance_free.py`; the simple product of KDEs in
`posterior_utils.combine_H0_posteriors` is printed for comparison). A hierarchical joint
fit is future work.
**Prior mismatch:** `combine_nuisance_free.py` uses `H0_PRIOR_MIN, MAX = 20, 140`, the
pipeline uses U(1, 200). log Z_AB is then off by ln(199/120)·(N−1) ≈ 14.7 for 30 events;
the combined posterior shape is not affected. Set both to the same range.
KDEs are hard-clipped at the prior edges, not reflected; this biases density near edges.

## 6. Sky kernel width

`SKY_BW_RAD = radians(0.11)`: weakly validated, on two mock HEALPix pixels only
(`diagnostics/validate_pointwise_catalog.py`). `diagnostics/measure_galaxy_clustering.py`
(GLADE+ nearest-neighbour separations) was written but its result never recorded — run it
and write the numbers here. Scan 0.05°–0.5° on one real event.

## 7. Reference parameters / heterodyne seed

`data_prep/event_ref_params.py` takes GWOSC point estimates; sky position, inclination,
polarisation and spins are usually not published, so `to_pipeline_seed()` fills generic
values (logged). A poor reference point makes the heterodyned likelihood less accurate:
compare logL at the reference with the maximum the sampler finds.
Minor: the `--prefetch` log line formats d_L with `%.1f` and would crash if an event has
no published d_L (not the case for the current 30).

## 8. Selection function: O1/O2 vs O3+ injections

The GWTC-5.0 file has semi-analytic injections for O1/O2 (detected = SNR > 10) and real
search injections for O3+ (detected = minimum FAR over that run's searches < 1, the
`far_threshold` in `sensitivity_selector.py`; check its units against the LVK `.md`).
Whether these are on the same footing was looked at with
`diagnostics/compare_injection_data_by_run.py` but not resolved. Also check N_eff per
event (noisy if < 4·N_events). N_inj per run is counted directly from the file by GPS
time (`run_inj_correction.py`; the older day-count method was removed in Dec 2026).

## 9. Clean up `pipeline/joint_pipeline_full.py` (task for you)

This file was deliberately left untouched in the Dec 2026 clean-up, because every result was made
with it. It still carries leftovers from development (old comments and header text, things that
are defined but not used, some printed messages). Tidy it up based on your own reading of the code
— and do not trust its comments or printed messages blindly; check them against what the code does.

Rules: change nothing that is computed unless you mean to; afterwards `sbatch tests/gpu_sanity_test.sh`
must still print `RESULT: PASS`, and `tests/trace_usage.sh` shows which functions a real run uses.
Record what you changed in `CHANGELOG.md`. Bigger refactor for later: `run_ns.py` `exec`s this file,
so everything is a global; turning it into a `build_likelihood(event)` function would help testing.

## 10. Very small galaxy z_err

Cleaned GLADE+: z_err min 2.9e-7, median 0.040, max 0.265; median z_err/(1+z) = 0.033
(mostly photo-z). The smallest values give extremely narrow Gaussians that the sampler
almost never hits, making the catalogue term spiky. Standard fix: a peculiar-velocity
floor `z_err_eff = sqrt(z_err² + σ_pv²)`, σ_pv ≈ 0.001–0.0015. Not done.

## 11. Heliocentric redshifts

The catalogue column used is `z_helio`; analyses normally use CMB-frame redshifts
(correction up to ~0.001) plus peculiar-velocity corrections. ~1 % in z for GW150914.

## 12. CHIMERA's GPU switch also moves jim and blackjax

`CHIMERA/utils/config.py` sets `jax_platform_name` globally at import from
`CHIMERA_ENABLE_GPU`. Without `export CHIMERA_ENABLE_GPU=true` everything runs on the CPU.
`slurm/submit_pipeline.sh` sets it; do the same in any manual or diagnostic GPU run.

## 13. `validate_pointwise_catalog.py` needs CHIMERA's MICE mock data

Set the environment variable `MICE_DATA_DIR` to a folder with CHIMERA's MICE mock catalogue and
mock PE file (not in git; they come with CHIMERA's example data).

## 14. Only O1–O3 events can be downloaded

`download_gwtc.py` / `event_ref_params.py` search GWTC-1, GWTC-2.1 and GWTC-3 only.
The selection function already covers O4a/O4b; add the O4 catalogue names to download O4 events.

## 15. Duplicate outputs per event — FIXED (29 Dec 2026)

`run_ns.py` used to write the samples three times (`posteriors/<event>_posterior.pkl`,
`ns_results_*.pkl`, an unweighted `ns_samples_*.csv`). It now writes only the posterior file;
see CHANGELOG. Older result folders still contain the extra files; they can be deleted.

## 16. Neutron-star events (GW170817, GW190425) do not fit this setup

**Status: open (found Dec 2026). Their H0 results should not be used.**

Two of the 30 events are binary neutron stars: GW170817 and GW190425_081805. The pipeline is set up
for black holes: it uses only **4 s of data** (±2 s around the merger) and the **IMRPhenomPv2**
waveform, which has no tidal effects. A neutron-star signal lasts minutes above 20 Hz, so most of it
is cut off, and the waveform model is wrong for it. Either exclude them from the catalogue analysis,
or treat them separately with a much longer data segment and a tidal waveform (e.g. a NRTidal model).
Once handled, **GW170817 is a valuable check**: its host galaxy (NGC 4993) and redshift are known, so
fixing the host gives a bright-siren H0 with a known published answer to compare with.

---

## Further ideas (suggestions, in a sensible order)

**Checks that need almost no new code**
1. **Compare each event's distance and masses with the LVK's published posteriors** (GWTC). The
   pipeline also measures d_L, chirp mass, ... If they agree, the strain part (data, PSD, heterodyne
   reference point) works, independently of any galaxy question.
2. **"No catalogue" runs (spectral sirens only):** switch the galaxy term off (background only) for a
   few events. Comparing with and without the catalogue shows how much information really comes from
   GLADE+, and whether the catalogue pulls H0 somewhere strange.
3. **Nested-sampling stability:** rerun one event with another random seed and with n_live = 1000; the
   H0 posterior should not change noticeably.
4. **GW170817 as a bright siren** (after issue 16): known host and redshift, known published answer.

**Testing the method**
5. **Mock catalogue tests** — issue 1, option (d). The most important validation.

**Science, once the method is validated**
6. **Fit the population (masses, rate) together with H0** instead of fixing it (issue 4); probably
   needs a joint multi-event sampler.
7. **Better galaxy weighting:** weight galaxies by luminosity (bright galaxies host more mergers), or
   use K-band instead of B-band.
8. **Deeper catalogues** for O3/O4 events (e.g. DESI Legacy Survey photometric redshifts), and add
   **O4 events** (issue 14).

**Making the repo easier to work on**
9. **CPU smoke tests in the repo:** small synthetic-input tests of the galaxy term, completeness,
   selection and combine steps (no data, no GPU, ~1 min) so anyone can check the code on a laptop.
10. **Run them automatically on GitHub** (GitHub Actions) on every push.
11. **Refactor `joint_pipeline_full.py`** into a function with a config file (issue 9); this makes the
   mock and no-catalogue variants much easier.
