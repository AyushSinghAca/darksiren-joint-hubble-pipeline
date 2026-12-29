"""
measure_galaxy_clustering.py -- independent check of the sky-kernel width
SKY_BW_RAD (0.11 deg in pipeline/joint_pipeline_full.py) against real GLADE+:
for random galaxies in a few redshift slices, the angular distance to the
nearest neighbour in the same slice (median and 16/84 percentiles).
Uses random subsamples (no fixed seed), so numbers vary slightly run to run.
Result not yet recorded -- see docs/KNOWN_ISSUES.md issue 6.

Run from the repo's top folder (CPU):
    python diagnostics/measure_galaxy_clustering.py
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

print("Loading GLADE+ galaxy data...")
gal = pd.read_hdf("data/glade/glade_plus_clean.h5", key="galaxies")
print(f"Loaded {len(gal)} galaxies")

ra = gal["RA"].to_numpy()
dec = gal["Dec"].to_numpy()
z = gal["z_helio"].to_numpy()

# nearest-neighbour angular separations among galaxies in the same redshift slice

Z_SLICES = [(0.01, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 0.5)]
SAMPLE_SIZE = 5000  # random subsample per slice, for speed

print(f"\n{'z range':>15} | {'n galaxies':>12} | {'median NN sep (deg)':>20} | "
      f"{'16th pct':>10} | {'84th pct':>10}")
print("-" * 80)

results = {}
for z_lo, z_hi in Z_SLICES:
    mask = (z >= z_lo) & (z < z_hi)
    n_in_slice = mask.sum()
    if n_in_slice < 10:
        print(f"{f'[{z_lo},{z_hi})':>15} | {n_in_slice:>12} | not enough galaxies, skipping")
        continue

    ra_slice = ra[mask]
    dec_slice = dec[mask]

    # subsample for speed if slice is huge
    if n_in_slice > SAMPLE_SIZE:
        idx = np.random.choice(n_in_slice, SAMPLE_SIZE, replace=False)
        ra_slice = ra_slice[idx]
        dec_slice = dec_slice[idx]

    # convert ra/dec (degrees) to unit-sphere xyz for accurate angular
    # nearest-neighbor search (avoids flat-sky distortion, especially near poles)
    ra_rad = np.radians(ra_slice)
    dec_rad = np.radians(dec_slice)
    x = np.cos(dec_rad) * np.cos(ra_rad)
    y = np.cos(dec_rad) * np.sin(ra_rad)
    zc = np.sin(dec_rad)
    points = np.column_stack([x, y, zc])

    tree = cKDTree(points)
    # query 2 nearest (1st is the point itself, 2nd is true nearest neighbor)
    dists_chord, _ = tree.query(points, k=2)
    nearest_chord = dists_chord[:, 1]

    # convert chord distance on unit sphere back to angular separation (degrees)
    angular_sep_deg = np.degrees(2 * np.arcsin(np.clip(nearest_chord / 2, 0, 1)))

    median_sep = np.median(angular_sep_deg)
    p16 = np.percentile(angular_sep_deg, 16)
    p84 = np.percentile(angular_sep_deg, 84)

    results[(z_lo, z_hi)] = {
        "median": median_sep, "p16": p16, "p84": p84, "n": len(ra_slice)
    }

    print(f"{f'[{z_lo},{z_hi})':>15} | {len(ra_slice):>12} | {median_sep:>20.4f} | "
          f"{p16:>10.4f} | {p84:>10.4f}")

print("\nCompare these real, measured separations against sky_bw_rad = 0.11 deg:")
print("  - If sky_bw_rad is CLOSE to or somewhat SMALLER than the median NN")
print("    separation, that's a good sign -- it means the bandwidth is roughly")
print("    matched to real clustering scale, not accidentally spanning multiple")
print("    unrelated galaxies/clusters.")
print("  - If sky_bw_rad is MUCH LARGER than typical separations, it's likely")
print("    still too wide and could pull in unrelated galaxies.")
print("  - If sky_bw_rad is MUCH SMALLER, it may be excluding real physical")
print("    neighbors that should count.")
