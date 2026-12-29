"""
build_completeness_data.py -- data preparation step 3 (of 7; the full order is
at the end of this text).

Run from the repo's top folder (login node is fine):
    python data_prep/build_completeness_data.py

Reads data/glade/GLADE+.txt and writes the two inputs of
build_schechter_completeness.py (step 4):
  data/glade/glade_plus_with_mag.h5   galaxies with usable redshift AND B magnitude
                                      (RA, Dec, z_helio, z_err, B; key "galaxies")
  data/glade/mag_limit.txt            GLADE+'s effective B-band magnitude limit
                                      (current value 19.29)

How the limit is found (Euclidean number-count test): for a complete sample
log10 N(<m) rises linearly with slope 0.6. The line is fitted to bright bins;
the first magnitude where the counts fall > 0.05 dex (~12%) below it is m_lim.

GLADE_COLUMNS below is also read by clean_glade.py -- keep the list here.
Known issue: redshifts used are heliocentric (z_helio), see KNOWN_ISSUES.md.

Data preparation order (all in data_prep/, run from the repo's top folder):
  1 download_glade.py  2 clean_glade.py  3 build_completeness_data.py
  4 build_schechter_completeness.py  5 get_events.py  6 check_and_remove_bad.py
  7 download_sensitivity.py
"""

import pandas as pd
import numpy as np

GLADE_COLUMNS = [
    "GLADE_no", "PGC_no", "GWGC_name", "HyperLEDA_name", "2MASS_name",
    "WISExSCOS_name", "SDSS_DR16Q_name", "Type", "RA", "Dec",
    "B", "B_err", "B_flag", "B_Abs", "J", "J_err", "H", "H_err",
    "K", "K_err", "W1", "W1_err", "W2", "W2_err", "W1_flag",
    "B_J", "B_J_err", "z_helio", "z_cmb", "z_flag", "v_err", "z_err",
    "d_L", "d_L_err", "dist_flag", "Mstar", "Mstar_err", "Mstar_flag",
    "merger_rate", "merger_rate_err",
]

print("Loading GLADE+ with B magnitude...")
usecols = ["RA", "Dec", "z_helio", "z_err", "dist_flag", "B", "B_flag"]
df = pd.read_csv("data/glade/GLADE+.txt", sep=r"\s+", names=GLADE_COLUMNS,
                  usecols=usecols, na_values="null")
print(f"Loaded {len(df)} rows")

valid = (df["dist_flag"] > 0) & df["z_helio"].notna() & (df["z_helio"] > 0) \
        & df["z_err"].notna() & (df["z_err"] > 0) & df["B"].notna()
df_valid = df[valid].copy()
print(f"Kept {len(df_valid)} / {len(df)} galaxies with usable redshift AND B magnitude")

# ============================================================
# Empirically determine the effective apparent magnitude limit
# using Euclidean number counts: log10(N(<m)) vs m should be a
# straight line (slope 0.6) for a complete sample in Euclidean space.
# The magnitude where counts fall below this line = completeness limit.
# ============================================================
mags = df_valid["B"].to_numpy()
mag_bins = np.arange(mags.min(), mags.max(), 0.1)
counts_cumulative = np.array([(mags < m).sum() for m in mag_bins])
log_counts = np.log10(np.maximum(counts_cumulative, 1))

# fit the slope-0.6 line only to bright bins (between the 5th and 40th
# percentile of the magnitudes), well inside the complete regime, so the
# faint-end turnover does not bias the fit
fit_mask = (mag_bins > np.percentile(mags, 5)) & (mag_bins < np.percentile(mags, 40))
slope_expected = 0.6
# fit intercept only, holding slope fixed at 0.6 (fixed by Euclidean geometry)
intercept = np.median(log_counts[fit_mask] - slope_expected * mag_bins[fit_mask])
expected_log_counts = slope_expected * mag_bins + intercept

# find where actual counts fall meaningfully below the expected line
deviation = expected_log_counts - log_counts
# completeness limit = brightest point where deviation exceeds a small threshold
incomplete_mask = deviation > 0.05  # counts are >~12% below Euclidean expectation
if incomplete_mask.any():
    mag_limit = mag_bins[incomplete_mask][0]
else:
    mag_limit = mags.max()

print(f"\nEstimated GLADE+ effective B-band magnitude limit: m_lim = {mag_limit:.2f}")
print("(This is the apparent magnitude where the catalog starts becoming")
print(" incomplete -- used below to compute the theoretical expected density.)")

# Save the magnitude-inclusive cleaned dataset for the completeness build
df_valid[["RA", "Dec", "z_helio", "z_err", "B"]].to_hdf(
    "data/glade/glade_plus_with_mag.h5", key="galaxies", mode="w"
)
print("\nSaved glade_plus_with_mag.h5 (RA, Dec, z_helio, z_err, B)")

with open("data/glade/mag_limit.txt", "w") as f:
    f.write(str(mag_limit))
print(f"Saved magnitude limit ({mag_limit:.3f}) to mag_limit.txt")
