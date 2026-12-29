"""
check_full_H0_sweep_pgal.py -- for one event, print the galaxy term
p_gal = fR*p_cat + (1-P_compl)*p_bkg and its two parts over the full H0 range
(1-200), to see which H0 values the catalogue favours. Written when
GW190503_185404 gave a high, tight H0 (median ~134.5) in Aug 2026.

Run from the repo's top folder (loads the full pipeline, GPU):
    EVENT_NAME=GW190503_185404 PYTHONPATH=pipeline:data_prep python diagnostics/check_full_H0_sweep_pgal.py
"""

exec(open("pipeline/joint_pipeline_full.py").read())

from CHIMERA.cosmo import z_from_dGW
from pointwise_catalog import p_cat_pointwise_chunked_v2

ra = ref_param_original["ra"]
dec = ref_param_original["dec"]
d_L_gpc = ref_param_original["d_L"] * _MPC_TO_GPC

print(f"\nFull H0 sweep for {EVENT_NAME} (real d_L={ref_param_original['d_L']:.1f} Mpc):")
print(f"Completeness model covers z in [{completeness_obj.z_min:.4f}, {completeness_obj.z_max:.4f}]\n")

for H0_test in [1.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0, 180.0, 200.0]:
    cosmo_lambdas = population_template.cosmo.update(H0=H0_test)
    z = float(z_from_dGW(cosmo_lambdas, jnp.atleast_1d(d_L_gpc))[0])

    p_cat = float(p_cat_pointwise_chunked_v2(
        ra, dec, z, cosmo_lambdas,
        gal_ra_chunks, gal_dec_chunks, gal_z_chunks, gal_z_err_chunks, valid_mask_chunks,
        sky_bw_rad=SKY_BW_RAD,
    ))
    fR = float(completeness_obj.fR(cosmo_lambdas))
    P_compl = float(completeness_obj.P_compl(jnp.atleast_1d(z))[0])
    p_bkg = float(completeness_obj.p_bkg(cosmo_lambdas, jnp.atleast_1d(z))[0])

    p_gal = fR * p_cat + (1.0 - P_compl) * p_bkg

    print(f"H0={H0_test:6.1f}: z={z:.4f}  P_compl={P_compl:.3f}  "
          f"fR*p_cat={fR*p_cat:.4e}  (1-P_compl)*p_bkg={(1-P_compl)*p_bkg:.4e}  "
          f"TOTAL p_gal={p_gal:.4e}")
