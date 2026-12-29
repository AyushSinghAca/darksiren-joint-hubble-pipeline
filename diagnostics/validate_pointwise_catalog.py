"""
validate_pointwise_catalog.py -- checks our point-wise galaxy term
(pointwise_catalog.p_cat_pointwise) against CHIMERA's own _sum_gaussians_ucv
for one sky pixel of CHIMERA's mock O5-like event, for several sky-kernel
widths (0.1-3 deg), and saves sky_bw_validation.png.

Uses CHIMERA's MOCK MICE catalogue and mock PE file (not GLADE+), because the
mock event was built on that catalogue. DATA_DIR below points to CHIMERA's
example data, kept on Tursa outside the repo. This is the only check of the
sky-kernel width so far (docs/KNOWN_ISSUES.md issue 6). Note: the final
printout still says the production width is 1.0 deg; it is now 0.11 deg.

Run from the repo's top folder (CPU):
    PYTHONPATH=pipeline python diagnostics/validate_pointwise_catalog.py
"""

import numpy as np
import h5py
import healpy as hp
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import CHIMERA
from CHIMERA.cosmo import flrw
from CHIMERA.catalog.catalog import _sum_gaussians_ucv
from CHIMERA.population.cosmo import dVcdz_at_z

import sys
sys.path.insert(0, ".")
from pointwise_catalog import p_cat_pointwise  # unchunked version; gives the same result as the chunked one

import os, sys
DATA_DIR = os.environ.get("MICE_DATA_DIR")  # CHIMERA's MICE mock catalogue + mock PE file
if not DATA_DIR:
    sys.exit("Set MICE_DATA_DIR to the folder with CHIMERA's MICE mock data (see docs/KNOWN_ISSUES.md, issue 13).")

# ============================================================
# 1. Load one event's pixel info from the pixelated PE file
# ============================================================
EVENT_IDX = 0
PIX_IDX = 2

f_pe = h5py.File(f"{DATA_DIR}/PE_O5Like_snr20_pixelated_nsidelist512-256-128-64-32-16-8_meanpixels15_skyconf0.9_nestFalse.h5", "r")

nside_event = int(f_pe["opt_nsides"][EVENT_IDX])
pix_ids = f_pe["pixels_opt_nsides"][EVENT_IDX]
ra_pix_all = f_pe["ra_pix"][EVENT_IDX]
dec_pix_all = f_pe["dec_pix"][EVENT_IDX]

valid = ~np.isnan(pix_ids)
pix_ids = pix_ids[valid].astype(int)
ra_pix_all = ra_pix_all[valid]
dec_pix_all = dec_pix_all[valid]

print(f"Event {EVENT_IDX}: nside={nside_event}, {len(pix_ids)} valid pixels")

query_ra = ra_pix_all[PIX_IDX]
query_dec = dec_pix_all[PIX_IDX]
target_pixel = pix_ids[PIX_IDX]

print(f"Testing pixel {target_pixel}: ra={query_ra:.4f} rad, dec={query_dec:.4f} rad "
      f"({np.degrees(query_ra):.2f} deg, {np.degrees(query_dec):.2f} deg)")

f_pe.close()

# ============================================================
# 2. Load MICE galaxy catalog, find galaxies in THIS exact pixel
# ============================================================
f_gal = h5py.File(f"{DATA_DIR}/parent_galaxy_catalog_1.6M_dVdz.h5", "r")
gal_ra_deg = f_gal["ra_gal"][()]
gal_dec_deg = f_gal["dec_gal"][()]
gal_z = f_gal["z_cgal"][()]
f_gal.close()

theta_gal = np.pi / 2 - np.radians(gal_dec_deg)
phi_gal = np.radians(gal_ra_deg)
gal_pix_at_nside = hp.ang2pix(nside_event, theta_gal, phi_gal, nest=False)

in_pixel_mask = gal_pix_at_nside == target_pixel
n_in_pixel = in_pixel_mask.sum()
print(f"Galaxies in target pixel (nside={nside_event}): {n_in_pixel}")

if n_in_pixel == 0:
    raise RuntimeError(
        "No galaxies found in this exact pixel -- try a different PIX_IDX."
    )

gal_z_in_pixel = gal_z[in_pixel_mask]

# ============================================================
# 3. CHIMERA's own ground-truth p_cat(z) for this pixel
# ============================================================
cosmo = flrw(H0=70.0, Om0=0.25, z_max=1.5)

z_grid = jnp.linspace(0.05, 1.35, 400)
z_err_frac = 0.001

z_err_per_gal = z_err_frac * (1.0 + gal_z_in_pixel)

p_cat_chimera = _sum_gaussians_ucv(
    np.asarray(z_grid), gal_z_in_pixel, z_err_per_gal, cosmo, weights=None
)

# ============================================================
# 4. Our pointwise function, at the SAME pixel center, same z_grid,
#    using a generous shortlist -- testing MULTIPLE candidate bandwidths
# ============================================================
radius_deg = 5.0
dra = gal_ra_deg - np.degrees(query_ra)
ddec = gal_dec_deg - np.degrees(query_dec)
rough_mask = (np.abs(dra) < radius_deg * 1.5) & (np.abs(ddec) < radius_deg * 1.5)

ra1 = np.radians(gal_ra_deg[rough_mask])
dec1 = np.radians(gal_dec_deg[rough_mask])
ra0, dec0 = query_ra, query_dec
cos_sep = (np.sin(dec1) * np.sin(dec0) + np.cos(dec1) * np.cos(dec0) * np.cos(ra1 - ra0))
sep_deg = np.degrees(np.arccos(np.clip(cos_sep, -1.0, 1.0)))
fine_mask = sep_deg < radius_deg
idx = np.where(rough_mask)[0][fine_mask]

shortlist_ra = jnp.radians(jnp.asarray(gal_ra_deg[idx]))
shortlist_dec = jnp.radians(jnp.asarray(gal_dec_deg[idx]))
shortlist_z = jnp.asarray(gal_z[idx])
print(f"Shortlisted {len(idx)} galaxies within {radius_deg} deg for pointwise eval")

# sky-kernel widths to compare with CHIMERA (production now uses 0.11 deg)
sky_bw_options_deg = [0.1, 0.25, 0.5, 1.0, 2.0, 3.0]
p_cat_pointwise_curves = {}

for bw_deg in sky_bw_options_deg:
    bw_rad = np.radians(bw_deg)
    vals = []
    for z in np.asarray(z_grid):
        v = p_cat_pointwise(
            query_ra, query_dec, z, cosmo,
            shortlist_ra, shortlist_dec, shortlist_z,
            z_err_frac=z_err_frac, sky_bw_rad=bw_rad,
        )
        vals.append(float(v))
    p_cat_pointwise_curves[bw_deg] = np.array(vals)

# ============================================================
# 5. Plot + numeric comparison
# ============================================================
fig, ax = plt.subplots(figsize=(9, 6))
chimera_norm = p_cat_chimera / np.trapz(p_cat_chimera, z_grid)
ax.plot(z_grid, chimera_norm, label="CHIMERA _sum_gaussians_ucv (ground truth)",
        color="black", linewidth=2.5)

colors = plt.cm.viridis(np.linspace(0, 1, len(sky_bw_options_deg)))
for (bw_deg, curve), c in zip(p_cat_pointwise_curves.items(), colors):
    norm = np.trapz(curve, z_grid)
    if norm > 0:
        ax.plot(z_grid, curve / norm, label=f"pointwise (bw={bw_deg} deg)",
                 linestyle="--", color=c)

ax.set_xlabel("z")
ax.set_ylabel("normalized p_cat(z)")
ax.set_title(f"Event {EVENT_IDX}, pixel {target_pixel}: sky_bw_rad sweep vs CHIMERA ground truth")
ax.legend()
plt.tight_layout()
plt.savefig("sky_bw_validation.png", dpi=150)
print("\nSaved comparison plot to sky_bw_validation.png")

peak_chimera = z_grid[np.argmax(p_cat_chimera)]
print(f"\nCHIMERA ground-truth peak z: {peak_chimera:.4f}")
print(f"\n{'bw (deg)':>10} | {'peak z':>8} | {'diff from truth':>16} | {'peak height (norm)':>18}")
print("-" * 60)
for bw_deg, curve in p_cat_pointwise_curves.items():
    if curve.sum() > 0:
        peak_pw = z_grid[np.argmax(curve)]
        peak_height = curve.max() / np.trapz(curve, z_grid)
        diff = abs(peak_pw - peak_chimera)
        print(f"{bw_deg:>10} | {peak_pw:>8.4f} | {diff:>16.4f} | {peak_height:>18.4f}")
    else:
        print(f"{bw_deg:>10} | (zero -- no galaxy support at this bandwidth)")

print("\nCurrent production setting is sky_bw_rad = 1.0 deg -- compare its row above")
print("to the smaller/larger options to see if it's actually the best match.")
