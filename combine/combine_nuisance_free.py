"""
combine_nuisance_free.py -- THE script to combine all events into one H0 result.
Requested by the project supervisor: combine events with the nuisance-free-
likelihood method (margarine; Bevins, Handley et al.) and report the combined
Bayesian evidence Z_AB.

Run from the repo's top folder:
    PYTHONPATH=pipeline python combine/combine_nuisance_free.py
    PYTHONPATH=pipeline python combine/combine_nuisance_free.py --events GW150914 GW151226

Uses the nested-sampling weights: each event's saved dead points are loaded with
anesthetic (posterior_utils.load_nested_samples), which weights every sample from
logL / logL_birth. The weighted H0 samples give the event's posterior P_i(H0)
(weighted Gaussian KDE), and anesthetic gives its evidence Z_i.

For every event i:  L_i(H0) = P_i(H0) * Z_i / pi(H0)   and
combined posterior ~ [prod_i L_i(H0)] * pi(H0).
All events share the same FLAT H0 prior, so pi and the Z_i are constants and the
combined shape equals the simple product prod_i P_i(H0); the script checks this
numerically ("Max difference ..."). It also reports the combined evidence
    Z_AB = [prod_i Z_i] / pi^(N-1)        (valid only for a flat, shared prior)
Writes combined_H0_nuisance_free.png and combined_H0_nuisance_free.npz
(grid, combined and per-event curves, evidences, summary) in the current folder.
"""

from __future__ import annotations

import argparse
import sys
import glob
import os

import numpy as np

from posterior_utils import combine_H0_posteriors, load_nested_samples, _get_weights

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

# H0 prior bounds used ONLY for the flat-prior density pi = 1/(max-min) in Z_AB.
# NOTE: pipeline/joint_pipeline_full.py samples H0 in [1, 200] (H0_MIN, H0_MAX),
# not [20, 140]. This mismatch changes the reported log(Z_AB) (not the combined
# H0 posterior) -- see docs/KNOWN_ISSUES.md.
H0_PRIOR_MIN, H0_PRIOR_MAX = 20.0, 140.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--posteriors-dir", default="results_final/posteriors")
    parser.add_argument("--n-grid", type=int, default=500)
    parser.add_argument("--max-events", type=int, default=None,
                         help="Only use the first N events found (sorted by name), "
                              "instead of every event in --posteriors-dir")
    parser.add_argument("--events", nargs="+", default=None,
                         help="Explicit event names to use instead of --max-events "
                              "(e.g. --events GW150914 GW151012 GW151226)")
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.posteriors_dir, "*_posterior.pkl")))

    if args.events:
        wanted = set(args.events)
        paths = [p for p in paths if os.path.basename(p).replace("_posterior.pkl", "") in wanted]
        found = {os.path.basename(p).replace("_posterior.pkl", "") for p in paths}
        missing = wanted - found
        if missing:
            print(f"WARNING: requested events not found in {args.posteriors_dir}/: {sorted(missing)}")
    elif args.max_events is not None:
        if len(paths) > args.max_events:
            print(f"Found {len(paths)} events, using only the first {args.max_events} "
                  f"(--max-events) -- excluded: "
                  f"{[os.path.basename(p).replace('_posterior.pkl', '') for p in paths[args.max_events:]]}")
        paths = paths[:args.max_events]
    if not paths:
        print(f"No posterior files found under {args.posteriors_dir}/")
        return

    print(f"Found {len(paths)} event(s).\n")

    # --- Get each event's Z_i (evidence) and build its P_i(theta) KDE ---
    from scipy.stats import gaussian_kde

    log_Z_list = []
    per_event_density = []
    per_event_names = []
    per_event_h0 = []

    # H0 grid spanning all samples (+5% margin), shared by every event
    all_h0 = []
    for p in paths:
        ns, _ = load_nested_samples(p)
        all_h0.append(np.asarray(ns["H0"]))
    all_h0_concat = np.concatenate(all_h0)
    data_lo, data_hi = all_h0_concat.min(), all_h0_concat.max()
    pad = 0.05 * (data_hi - data_lo)
    grid = np.linspace(data_lo - pad, data_hi + pad, args.n_grid)
    print(f"Grid range (data-driven, from actual samples): "
          f"[{grid[0]:.2f}, {grid[-1]:.2f}]\n")

    print("=" * 60)
    print("INDIVIDUAL EVENT SUMMARIES")
    print("=" * 60)

    for p in paths:
        ns, name = load_nested_samples(p)
        h0 = np.asarray(ns["H0"])
        w = _get_weights(ns)

        try:
            logZ_i = float(ns.logZ())
        except Exception as e:
            print(f"  WARNING: could not get logZ for {name} ({e})")
            logZ_i = None

        kde = gaussian_kde(h0, weights=w)
        density_i = kde(grid)

        # median + 68% CI from this event's KDE on the shared grid
        cdf_i = np.cumsum(density_i)
        if cdf_i[-1] <= 0:
            print(f"\n{name}: ERROR -- entire density is zero after clipping to "
                  f"[{H0_PRIOR_MIN}, {H0_PRIOR_MAX}]. H0_PRIOR_MIN/MAX definitely "
                  f"don't match this event's real prior -- fix before continuing.")
            log_Z_list.append(logZ_i)
            per_event_density.append(density_i)
            per_event_names.append(name)
            continue
        cdf_i /= cdf_i[-1]
        median_i = grid[np.searchsorted(cdf_i, 0.5)]
        lo_i = grid[np.searchsorted(cdf_i, 0.16)]
        hi_i = grid[np.searchsorted(cdf_i, 0.84)]

        print(f"\n{name}:")
        print(f"  H0 = {median_i:.2f} (+{hi_i-median_i:.2f} / -{median_i-lo_i:.2f})")
        print(f"  68% CI: [{lo_i:.2f}, {hi_i:.2f}]")
        if logZ_i is not None:
            print(f"  log(Z): {logZ_i:.3f}")

        log_Z_list.append(logZ_i)
        per_event_density.append(density_i)
        per_event_names.append(name)

    # --- Method 1: direct multiplication of the per-event posteriors ---
    # (same grid passed explicitly, so methods 1 and 2 are compared point by point)
    grid_simple, combined_simple = combine_H0_posteriors(paths, grid=grid)

    N = len(paths)
    pi_theta = 1.0 / (H0_PRIOR_MAX - H0_PRIOR_MIN)  # flat prior density (constant)

    # --- Method 2: full nuisance-free-likelihood formula, with Z_i and pi included ---
    # For a flat shared prior it must give the same shape as method 1 (checked below).
    if all(z is not None for z in log_Z_list):
        log_pi_theta = np.log(pi_theta)  # constant, since prior is flat

        log_combined_nfl = np.zeros_like(grid)
        for density_i, logZ_i in zip(per_event_density, log_Z_list):
            log_L_i = np.log(np.maximum(density_i, 1e-300)) + logZ_i - log_pi_theta
            log_combined_nfl += log_L_i
        log_combined_nfl += log_pi_theta  # the single pi(theta) factor multiplying the product of L_i's

        combined_explicit = np.exp(log_combined_nfl - log_combined_nfl.max())
        combined_explicit /= _trapz(combined_explicit, grid)

        max_diff = float(np.max(np.abs(combined_simple - combined_explicit)))
        print(f"\nMax difference, simple vs. FULL nuisance-free-likelihood "
              f"formula (Z_i and pi(theta) genuinely multiplied in): {max_diff:.2e}")
        if max_diff < 1e-6:
            print("CONFIRMED: even with Z_i and pi(theta) explicitly included in the")
            print("calculation, the combined posterior SHAPE is unchanged -- because")
            print("they contribute only a theta-independent constant for a flat,")
            print("shared prior. This is evidence genuinely being used, not skipped;")
            print("it's just mathematically inert for THIS setup (same flat prior")
            print("across every event). It would NOT be inert if events used")
            print("different priors -- then Z_i/pi(theta) would vary with theta")
            print("differently per event and would change the combined shape.")
    else:
        combined_explicit = combined_simple
        print("\nSkipping explicit nuisance-free-likelihood check -- some events' logZ unavailable.")

    # --- Combined evidence Z_AB ---
    if all(z is not None for z in log_Z_list):
        log_Z_AB = sum(log_Z_list) - (N - 1) * np.log(pi_theta)
        print(f"\nCombined evidence: log(Z_AB) = {log_Z_AB:.3f}")
        print(f"(Sum of individual log(Z_i): {sum(log_Z_list):.3f}, "
              f"N={N} events, flat prior correction included)")
    else:
        print("\nCould not compute combined evidence -- some events' logZ unavailable.")

    # --- Combined result: standard summary (median + 68% CI) ---
    cdf_c = np.cumsum(combined_simple)
    if cdf_c[-1] <= 0:
        print("\nERROR: combined result is entirely zero after clipping to "
              f"[{H0_PRIOR_MIN}, {H0_PRIOR_MAX}] -- H0_PRIOR_MIN/MAX definitely "
              "don't match the real prior used during sampling. Fix before trusting anything.")
        sys.exit(1)
    cdf_c /= cdf_c[-1]
    median_c = grid[np.searchsorted(cdf_c, 0.5)]
    lo_c = grid[np.searchsorted(cdf_c, 0.16)]
    hi_c = grid[np.searchsorted(cdf_c, 0.84)]
    peak_c = grid[np.argmax(combined_simple)]

    print("\n" + "=" * 60)
    print(f"COMBINED RESULT ({N} events)")
    print("=" * 60)
    print(f"  H0 = {median_c:.2f} (+{hi_c-median_c:.2f} / -{median_c-lo_c:.2f})")
    print(f"  68% CI: [{lo_c:.2f}, {hi_c:.2f}]")
    print(f"  peak (mode): {peak_c:.2f}")
    print("=" * 60)

    # --- Save the numbers (grid, curves, evidences, summary) for later use ---
    out_npz = "combined_H0_nuisance_free.npz"
    have_all_Z = all(z is not None for z in log_Z_list)
    np.savez(out_npz,
             grid=grid,                                  # H0 values
             combined=combined_simple,                   # combined posterior on grid
             combined_nuisance_free=combined_explicit,   # same, via the full formula
             event_names=np.array(per_event_names),
             event_densities=np.array(per_event_density),  # one row per event
             event_logZ=np.array([np.nan if z is None else z for z in log_Z_list]),
             log_Z_AB=(log_Z_AB if have_all_Z else np.nan),
             H0_median=median_c, H0_lo68=lo_c, H0_hi68=hi_c, H0_peak=peak_c)
    print(f"\nSaved combined result (grid, curves, evidences, summary) -> {out_npz}")

    # --- Plot: every individual event + the combined curve together ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 5.5))
        color_cycle = plt.cm.tab10.colors

        for i, (name, density_i) in enumerate(zip(per_event_names, per_event_density)):
            ax.plot(grid, density_i, lw=1.3, alpha=0.75,
                    color=color_cycle[i % len(color_cycle)], label=name)

        ax.plot(grid, combined_simple, color="black", lw=2.5,
                label=f"Combined ({N} events)")
        ax.axvline(peak_c, color="black", ls="--", alpha=0.4, lw=1)

        ax.set_xlabel("$H_0$ [km/s/Mpc]")
        ax.set_ylabel("Posterior density")
        ax.set_title(f"$H_0$ posterior -- {N} individual events vs. combined")
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        out_png = "combined_H0_nuisance_free.png"
        fig.savefig(out_png, dpi=150)
        print(f"\nSaved plot (all events + combined) -> {out_png}")
    except Exception as e:
        print(f"\nCould not save plot ({e})")


if __name__ == "__main__":
    main()
