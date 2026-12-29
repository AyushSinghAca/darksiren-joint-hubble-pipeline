"""
inspect_completeness_pieces.py -- two independent checks of the inputs to the
completeness model (data_prep/build_schechter_completeness.py):

1. Theory: at each z, the luminosity cut x_lim = L_lim/L* implied by the
   magnitude limit in data/glade/mag_limit.txt, and where it passes the
   integration cut-off x_max = 50 (expected density then set to 0).
2. Data: the observed GLADE+ galaxy density in a few redshift shells,
   printing every intermediate number (counts, dV/dz, shell volume).

Run from the repo's top folder (CPU):
    PYTHONPATH=pipeline python diagnostics/inspect_completeness_pieces.py
"""

import numpy as np
import pandas as pd
import jax.numpy as jnp
import sys
sys.path.insert(0, ".")
from CHIMERA.cosmo import flrw
from CHIMERA.population.cosmo import dVcdz_at_z, dL_at_z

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

with open("data/glade/mag_limit.txt") as f:
    m_lim = float(f.read().strip())

cosmo = flrw(H0=H0_FIDUCIAL, Om0=0.3065, z_max=1.5)

print("=" * 70)
print("PART 1: THEORETICAL MODEL -- why does it hit zero?")
print("=" * 70)
print(f"m_lim = {m_lim:.3f}, Lstar = {Lstar:.4f} (1e10 Lsun), phistar = {phistar:.6f}\n")

test_z = [0.1, 0.2, 0.3, 0.4, 0.5, 0.56, 0.6, 0.7, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
for z in test_z:
    dL_Mpc = float(np.asarray(dL_at_z(cosmo, jnp.asarray([z])))[0]) * 1000.0
    mu = 5 * np.log10(max(dL_Mpc, 1e-8)) + 25.0
    M_lim = m_lim - mu
    L_lim_Lsun = 10 ** (0.4 * (MBSun - M_lim))
    L_lim = L_lim_Lsun / 1e10
    x_lim = max(L_lim / Lstar, 1e-6)
    hits_cutoff = x_lim >= 50.0
    print(f"z={z:.2f}: d_L={dL_Mpc:8.1f} Mpc, mu={mu:6.2f}, M_lim={M_lim:7.2f}, "
          f"x_lim={x_lim:10.3f}  {'-> HITS x_max=50 CUTOFF (forced to 0)' if hits_cutoff else ''}")

print("\n" + "=" * 70)
print("PART 2: REAL GLADE+ OBSERVED DENSITY -- independent check")
print("=" * 70)

print("Loading GLADE+ data...")
gal = pd.read_hdf("data/glade/glade_plus_with_mag.h5", key="galaxies")
gal_z = gal["z_helio"].to_numpy()
print(f"Loaded {len(gal_z)} galaxies\n")

SKY_AREA_DEG2 = 41253.0
SKY_AREA_SR = SKY_AREA_DEG2 * (np.pi / 180.0) ** 2
print(f"Sky area: {SKY_AREA_DEG2} deg^2 = {SKY_AREA_SR:.4f} sr "
      f"(4*pi = {4*np.pi:.4f} sr -- should match, confirms full-sky assumption)")

test_bins = [(0.0, 0.05), (0.15, 0.20), (0.35, 0.40), (0.50, 0.56), (0.60, 0.70)]
for z_lo, z_hi in test_bins:
    z_center = 0.5 * (z_lo + z_hi)
    dz = z_hi - z_lo
    count = int(np.sum((gal_z >= z_lo) & (gal_z < z_hi)))

    dVdz = float(np.asarray(dVcdz_at_z(cosmo, jnp.asarray([z_center])))[0]) * 1e9  # Gpc^3 -> Mpc^3
    shell_volume = dVdz * dz * (SKY_AREA_SR / (4 * np.pi))
    rho_obs = count / max(shell_volume, 1e-10)

    print(f"\nz in [{z_lo:.2f}, {z_hi:.2f}]: raw_count={count}, "
          f"dV/dz={dVdz:.4e} Mpc^3, shell_volume={shell_volume:.4e} Mpc^3, "
          f"rho_obs={rho_obs:.4e} Mpc^-3")
