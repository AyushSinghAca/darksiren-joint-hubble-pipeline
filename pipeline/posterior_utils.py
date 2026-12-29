"""
posterior_utils.py -- save and reload one event's nested-sampling posterior,
and combine the H0 posteriors of several events.

Nested-sampling dead points are NOT equally weighted. We therefore save
loglikelihood and loglikelihood_birth with the samples; on reload,
anesthetic.NestedSamples turns them into the correct weights.

Used by:
    pipeline/run_ns.py            save_posterior()  -> <OUTPUT_DIR>/posteriors/<event>_posterior.pkl
    combine/combine_nuisance_free.py, combine/get_h0_summary.py
                                  load_nested_samples(), _get_weights(),
                                  combine_H0_posteriors()
    verify_weights_api()          only for debugging the weights (see its docstring)

combine_H0_posteriors(): weighted KDE of each event's H0 samples on a common
grid, log densities added (= posteriors multiplied; valid because the H0 prior
is flat), then normalised. The "nuisance-free" combination in
combine/combine_nuisance_free.py is the one asked for by the supervisor; this
simple product is printed there for comparison.
"""

from __future__ import annotations

import os
import pickle

import numpy as np

# np.trapz was renamed to np.trapezoid in NumPy 2.0 -- support both.
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


POSTERIOR_DIR = "posteriors"

# anesthetic.NestedSamples method that returns the per-sample weights
WEIGHTS_METHOD_NAME = "get_weights"


def save_posterior(samples, physical: dict, event_name: str, outdir: str = POSTERIOR_DIR) -> str:
    """Save samples + loglikelihood + loglikelihood_birth (needed to
    recompute the weights later) to <outdir>/<event>_posterior.pkl."""
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{event_name}_posterior.pkl")

    payload = {
        "event": event_name,
        "physical": {k: np.asarray(v) for k, v in physical.items()},
        "loglikelihood": np.asarray(samples.loglikelihood),
        "loglikelihood_birth": np.asarray(samples.loglikelihood_birth),
    }

    tmp = path + ".part"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f)
    os.replace(tmp, path)  # atomic: never leaves a half-written file

    print(f"Saved posterior for {event_name} -> {path}")
    return path


def load_nested_samples(path: str):
    """Reload a saved posterior as an anesthetic.NestedSamples object.
    Returns (nested_samples, event_name)."""
    import time
    import anesthetic

    t0 = time.time()
    with open(path, "rb") as f:
        payload = pickle.load(f)
    t1 = time.time()
    print(f"  [{path}] pickle.load: {t1 - t0:.1f}s, "
          f"{len(payload['loglikelihood'])} points")

    ns = anesthetic.NestedSamples(
        data=payload["physical"],
        logL=payload["loglikelihood"],
        logL_birth=payload["loglikelihood_birth"],
    )
    t2 = time.time()
    print(f"  [{path}] anesthetic.NestedSamples() construction: {t2 - t1:.1f}s")

    return ns, payload["event"]


def verify_weights_api(example_path: str):
    """Print every weight-like attribute of a saved posterior's NestedSamples
    object -- use if anesthetic ever renames get_weights (WEIGHTS_METHOD_NAME).
    run_ns.py points to this if the weighted summary fails."""
    ns, name = load_nested_samples(example_path)
    print(f"Loaded {name}, {len(ns)} samples.")
    print("\nAttributes/methods on the NestedSamples object containing 'weight':")
    candidates = [a for a in dir(ns) if "weight" in a.lower()]
    print(candidates)

    for cand in candidates:
        try:
            val = getattr(ns, cand)
            val = val() if callable(val) else val
            val = np.asarray(val)
            print(f"\n{cand}: shape={val.shape}, sum={val.sum():.4f}, "
                  f"min={val.min():.4g}, max={val.max():.4g}")
            print(f"  (sum should be close to 1.0 if these are normalized posterior weights, "
                  f"or close to len(ns)={len(ns)} if unnormalized/count-like)")
        except Exception as e:
            print(f"\n{cand}: could not call/inspect -- {e}")

    print(f"\nCurrently configured WEIGHTS_METHOD_NAME = '{WEIGHTS_METHOD_NAME}' "
          f"-- update this at the top of posterior_utils.py if a different "
          f"candidate above looks like the right one.")

def _get_weights(ns) -> np.ndarray:
    attr = getattr(ns, WEIGHTS_METHOD_NAME)
    val = attr() if callable(attr) else attr
    return np.asarray(val)


def combine_H0_posteriors(paths: list, n_grid: int = 500, grid: np.ndarray = None):
    """Product of the events' H0 posteriors on a common grid (flat H0 prior).
    Returns (grid, combined_density); combined_density integrates to 1."""
    from scipy.stats import gaussian_kde

    per_event = []
    for p in paths:
        ns, name = load_nested_samples(p)
        h0 = np.asarray(ns["H0"])
        w = _get_weights(ns)
        per_event.append((name, h0, w))
        print(f"{name}: {len(h0)} samples, weighted mean H0 = {np.average(h0, weights=w):.3f}")

    if grid is None:
        lo = min(h0.min() for _, h0, _ in per_event)
        hi = max(h0.max() for _, h0, _ in per_event)
        grid = np.linspace(lo, hi, n_grid)

    log_density_sum = np.zeros_like(grid)
    for name, h0, w in per_event:
        import time
        t0 = time.time()
        kde = gaussian_kde(h0, weights=w)
        t1 = time.time()
        density = kde(grid)
        t2 = time.time()
        print(f"  [{name}] gaussian_kde fit: {t1 - t0:.1f}s, "
              f"eval on {len(grid)} grid points: {t2 - t1:.1f}s")
        log_density_sum += np.log(np.maximum(density, 1e-300))

    # Subtract max before exponentiating for numerical stability, then
    # normalize so the result integrates to 1 over the grid.
    combined = np.exp(log_density_sum - log_density_sum.max())
    combined /= _trapz(combined, grid)

    print(f"\nCombined {len(paths)} events. "
          f"Combined H0 posterior peak near {grid[np.argmax(combined)]:.2f}")

    return grid, combined
