"""
build_schechter_completeness.py -- data preparation step 4 (of 7).

Run from the repo's top folder, after build_completeness_data.py:
    python data_prep/build_schechter_completeness.py

Writes data/glade/schechter_completeness.npz, which
pipeline/schechter_completeness_class.py reads to give P_compl(z), the
catalogue completeness used in the galaxy term.

Method: completeness(z) = observed galaxy density(z) / expected density(z) in
150 redshift bins between 0.001 and 1.5. Expected density = B-band Schechter
function (alpha=-1.07, L*=2.45e10 Lsun, phi*=5.5e-3 Mpc^-3 at h=0.7)
integrated above the luminosity a galaxy needs to be brighter than m_lim
(data/glade/mag_limit.txt) at that redshift. Cosmology fixed: H0=70, Om0=0.3065.
Bins expecting < 1 galaxy are set to 0. A sigmoid 1/(1+exp((z-z0)/width)) is
fitted to the remaining bins and saved as well.

Why not CHIMERA's own homogeneous_completeness class: its
compute_completeness_interpolants uses self.nmasks, which that class never
defines (it belongs to mask_completeness), so it looked broken.

*** KNOWN ISSUE 0 (KNOWN_ISSUES.md) -- NOT FIXED ***
The current npz has sigmoid z0 = 11,132,288 and width = 3,120,412: the fit
"succeeded" with nonsense values, so P_compl is ~0.97 at EVERY redshift.
Also, because the expected density only counts galaxies above the flux limit,
observed/expected is ~1 up to z = 0.5 by construction (a flux-limited ratio,
not the true fraction of galaxies in the catalogue). This must be redone
before any H0 result can be trusted.
"""

import numpy as np
import pandas as pd
import jax.numpy as jnp
import jax
from scipy.special import gamma as gamma_func
from scipy.special import gammaincc
from scipy.special import logsumexp

import sys
sys.path.insert(0, ".")
from CHIMERA.cosmo import flrw
from CHIMERA.population.cosmo import dVcdz_at_z

LBstar07 = 2.45
phiBstar07 = 5.5e-3
alphaB07 = -1.07
MBSun = 5.498

H0_FIDUCIAL = 70.0

def get_SchParams(Lstar, phistar, h0):
    Lstar_h = Lstar * (h0 / 0.7) ** (-2)
    phistar_h = phistar * (h0 / 0.7) ** 3
    return Lstar_h, phistar_h

Lstar, phistar = get_SchParams(LBstar07, phiBstar07, H0_FIDUCIAL / 100.0)
print(f"Schechter params at H0={H0_FIDUCIAL}: Lstar={Lstar:.4f} (1e10 Lsun), "
      f"phistar={phistar:.6f} Mpc^-3, alpha={alphaB07}")

with open("data/glade/mag_limit.txt") as f:
    m_lim = float(f.read().strip())
print(f"Using empirically-determined magnitude limit m_lim = {m_lim:.3f}")

cosmo = flrw(H0=H0_FIDUCIAL, Om0=0.3065, z_max=1.5)

def dL_at_z_Mpc(z_array):
    from CHIMERA.population.cosmo import dL_at_z
    return np.asarray(dL_at_z(cosmo, jnp.asarray(z_array))) * 1000.0

def theory_density_schechter(z_array):
    z_array = np.atleast_1d(np.asarray(z_array, dtype=float))
    z_safe = np.maximum(z_array, 1e-4)

    dL_Mpc = dL_at_z_Mpc(z_safe)
    mu = 5 * np.log10(np.maximum(dL_Mpc, 1e-8)) + 25.0
    M_lim = m_lim - mu

    L_lim_Lsun = 10 ** (0.4 * (MBSun - M_lim))
    L_lim = L_lim_Lsun / 1e10
    x_lim = np.maximum(L_lim / Lstar, 1e-6)

    # Integrate the Schechter function from x_lim to x_max = 50 in log space
    # (trapezoid rule with logsumexp) for precision near the upper end.
    # If x_lim >= x_max the integral is negligible and the density is 0.
    x_max = 50.0
    n_pts = 2000
    log_n_density = np.full_like(x_lim, -np.inf)
    for i, xl in enumerate(x_lim):
        if xl >= x_max:
            log_n_density[i] = -np.inf
            continue
        x_grid = np.linspace(xl, x_max, n_pts)
        dx = x_grid[1] - x_grid[0]
        log_integrand = alphaB07 * np.log(x_grid) - x_grid
        log_weights = np.full(n_pts, np.log(dx))
        log_weights[0] -= np.log(2)
        log_weights[-1] -= np.log(2)
        log_integral = logsumexp(log_integrand + log_weights)
        log_n_density[i] = np.log(phistar) + log_integral

    n_density = np.exp(np.clip(log_n_density, -700, 700))
    n_density = np.where(np.isneginf(log_n_density), 0.0, n_density)
    return n_density

print("Loading GLADE+ galaxy data (with magnitudes)...")
gal = pd.read_hdf("data/glade/glade_plus_with_mag.h5", key="galaxies")
gal_z = gal["z_helio"].to_numpy()
print(f"Loaded {len(gal_z)} galaxies")

SKY_AREA_DEG2 = 41253.0
SKY_AREA_SR = SKY_AREA_DEG2 * (np.pi / 180.0) ** 2

Z_MIN, Z_MAX = 0.001, 1.5
N_BINS = 150
z_edges = np.linspace(Z_MIN, Z_MAX, N_BINS + 1)
z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])

counts, _ = np.histogram(gal_z, bins=z_edges)

dVdz = np.asarray(dVcdz_at_z(cosmo, jnp.asarray(z_centers))) * 1e9
dz = z_edges[1] - z_edges[0]
shell_volume = dVdz * dz * (SKY_AREA_SR / (4 * np.pi))
rho_obs = counts / np.maximum(shell_volume, 1e-10)

rho_theo = theory_density_schechter(z_centers)

# Reliability floor (added 28 Aug 2026): where the model expects fewer than
# 1 galaxy in a bin, observed/expected is pure noise (it produced a 0/1/0/1
# pattern at high z), so completeness is set to 0 there.
RELIABILITY_THRESHOLD = 1.0
expected_count_per_bin = rho_theo * shell_volume
reliable_mask = expected_count_per_bin >= RELIABILITY_THRESHOLD

completeness_raw = np.clip(rho_obs / np.maximum(rho_theo, 1e-30), 0.0, 1.0)
completeness_raw = np.where(reliable_mask, completeness_raw, 0.0)

n_unreliable = int((~reliable_mask).sum())
if n_unreliable > 0:
    z_unreliable_start = z_centers[~reliable_mask].min()
    print(f"\nNOTE: {n_unreliable}/{len(z_centers)} bins (z >= {z_unreliable_start:.3f}) "
          f"have < {RELIABILITY_THRESHOLD} expected galaxies -- completeness forced "
          f"to 0 there (statistically unreliable to estimate from GLADE+ alone).")

print("\nz_center | observed density | theoretical density | completeness")
for zc, ro, rt, c in zip(z_centers[::5], rho_obs[::5], rho_theo[::5], completeness_raw[::5]):
    print(f"{zc:8.3f} | {ro:16.6e} | {rt:18.6e} | {c:12.4f}")

# --- Fit a smooth sigmoid to the reliable bins only, so the pipeline gets a
# smooth P_compl(z) instead of a stepped table (the table's cliff caused a
# jump in the background term). If the fit fails, NaN is saved and
# schechter_completeness_class.py falls back to the table.
# NOTE: the fit currently returns nonsense values -- see KNOWN ISSUE 0 above.
from scipy.optimize import curve_fit

def sigmoid_completeness(z, z0, width):
    return 1.0 / (1.0 + np.exp((z - z0) / width))

z_fit = z_centers[reliable_mask]
c_fit = completeness_raw[reliable_mask]

sigmoid_z0, sigmoid_width = np.nan, np.nan
if len(z_fit) >= 5:
    try:
        below_half = z_fit[c_fit < 0.5]
        z0_guess = below_half.min() if len(below_half) > 0 else z_fit[-1]
        popt, _ = curve_fit(sigmoid_completeness, z_fit, c_fit,
                             p0=[z0_guess, 0.05], maxfev=10000)
        sigmoid_z0, sigmoid_width = popt
        print(f"\nFitted sigmoid completeness: z0={sigmoid_z0:.4f}, width={sigmoid_width:.4f}")
    except Exception as e:
        print(f"\nWARNING: sigmoid fit failed ({e}) -- schechter_completeness_class.py "
              f"will fall back to the discrete table.")
else:
    print("\nWARNING: too few reliable bins to fit a sigmoid -- "
          "schechter_completeness_class.py will fall back to the discrete table.")

np.savez("data/glade/schechter_completeness.npz",
         z_centers=z_centers, completeness=completeness_raw,
         rho_obs=rho_obs, rho_theo=rho_theo,
         sigmoid_z0=sigmoid_z0, sigmoid_width=sigmoid_width)
print("\nSaved schechter_completeness.npz (with fitted sigmoid parameters)")
