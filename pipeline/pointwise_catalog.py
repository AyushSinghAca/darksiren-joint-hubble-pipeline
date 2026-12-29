"""
pointwise_catalog.py -- the galaxy-catalogue term p_gal(ra, dec, z), evaluated at
one continuous sky position and redshift (what the sampler needs at every step).

    p_gal = fR * p_cat + (1 - P_compl) * p_bkg          (same formula as CHIMERA)

p_cat: every galaxy contributes a Gaussian in redshift (its own z and z_err,
times dVc/dz) and a Gaussian in angular separation from the query point
(bandwidth sky_bw_rad); p_cat is the sky-weighted average of the redshift
Gaussians. The redshift part follows CHIMERA's _sum_gaussians_ucv; the sky
weighting is our own addition (not in CHIMERA). If the total sky weight is
below 1e-6 (no galaxies nearby) p_cat = 0 and only the background term is left.
The whole sky and the whole catalogue are always used (no sky patch).

fR, P_compl, p_bkg come from the completeness object
(pipeline/schechter_completeness_class.py).

Used by the pipeline (joint_pipeline_full.py):
    load_full_catalog_as_jax  -> degrees to radians, once
    _pad_galaxy_arrays_v2     -> split the ~22M galaxies into equal chunks, once
    p_gal_pointwise_chunked_v2 -> p_gal at one point; loops over chunks with
                                  jax.lax.scan so GPU memory stays bounded
Each galaxy uses its OWN GLADE+ z_err (v2 = per-galaxy z_err).

p_cat_pointwise (no chunks, one scalar z_err_frac) is kept only for
diagnostics/validate_pointwise_catalog.py.

Open points (see KNOWN_ISSUES.md): sky_bw_rad (0.11 deg in the pipeline) is a
free choice, not tuned; the normalisation of p_cat has not been checked
against CHIMERA's pixelated p_cat on a real event.
"""

import jax
import jax.numpy as jnp
from functools import partial

from CHIMERA.utils.angles import angular_separation_from_LOS
from CHIMERA.population.cosmo import dVcdz_at_z


def load_full_catalog_as_jax(galaxy_ra_deg, galaxy_dec_deg, galaxy_z):
    """Whole catalogue (no filtering) as jnp arrays, angles in radians.
    Call once before sampling."""
    return (
        jnp.radians(jnp.asarray(galaxy_ra_deg)),
        jnp.radians(jnp.asarray(galaxy_dec_deg)),
        jnp.asarray(galaxy_z),
    )


@partial(jax.jit, static_argnums=())
def p_cat_pointwise(ra, dec, z, cosmo_lambdas,
                     gal_ra_rad, gal_dec_rad, gal_z,
                     z_err_frac=0.001, sky_bw_rad=0.02):
    """p_cat at one (ra, dec, z) [radians], all galaxies at once (no chunks),
    with z_err = z_err_frac * (1 + z_galaxy) for every galaxy.
    Only used by diagnostics/validate_pointwise_catalog.py."""
    z_err = z_err_frac * (1.0 + gal_z)

    # redshift weight, as CHIMERA's _sum_gaussians_ucv
    z_weight = jnp.exp(-0.5 * ((z - gal_z) / z_err) ** 2) / (
        jnp.sqrt(2.0 * jnp.pi) * z_err
    )
    z_weight *= dVcdz_at_z(cosmo_lambdas, jnp.atleast_1d(z))[0]

    # sky weight (our addition, not in CHIMERA)
    sep = angular_separation_from_LOS(gal_ra_rad, gal_dec_rad, ra, dec)
    sky_weight = jnp.exp(-0.5 * (sep / sky_bw_rad) ** 2)

    # sky-weighted average; exactly 0 if there are no galaxies nearby
    MIN_SKY_SUPPORT = 1e-6  # in units of sky_weight (unitless, max 1 per galaxy)
    sky_weight_sum = jnp.sum(sky_weight)
    raw_density = jnp.sum(z_weight * sky_weight) / jnp.maximum(sky_weight_sum, 1e-300)
    return jnp.where(sky_weight_sum > MIN_SKY_SUPPORT, raw_density, 0.0)


def _pad_galaxy_arrays_v2(gal_ra_rad, gal_dec_rad, gal_z, gal_z_err, chunk_size):
    """Pad the galaxy arrays to a multiple of chunk_size and reshape to
    (n_chunks, chunk_size). valid_mask is 0 for padded rows, so they add
    nothing; padded z_err is 1.0 only to avoid dividing by zero."""
    n_gal = gal_ra_rad.shape[0]
    n_chunks = -(-n_gal // chunk_size)  # ceil division
    pad_len = n_chunks * chunk_size - n_gal

    gal_ra_p = jnp.pad(gal_ra_rad, (0, pad_len))
    gal_dec_p = jnp.pad(gal_dec_rad, (0, pad_len))
    gal_z_p = jnp.pad(gal_z, (0, pad_len))
    gal_z_err_p = jnp.pad(gal_z_err, (0, pad_len), constant_values=1.0)
    valid_mask = jnp.pad(jnp.ones(n_gal), (0, pad_len), constant_values=0.0)

    return (
        gal_ra_p.reshape(n_chunks, chunk_size),
        gal_dec_p.reshape(n_chunks, chunk_size),
        gal_z_p.reshape(n_chunks, chunk_size),
        gal_z_err_p.reshape(n_chunks, chunk_size),
        valid_mask.reshape(n_chunks, chunk_size),
    )


@partial(jax.jit, static_argnums=())
def p_cat_pointwise_chunked_v2(ra, dec, z, cosmo_lambdas,
                                gal_ra_chunks, gal_dec_chunks, gal_z_chunks,
                                gal_z_err_chunks, valid_mask_chunks,
                                sky_bw_rad=0.02):
    """p_cat at one (ra, dec, z), summed chunk by chunk with jax.lax.scan,
    using each galaxy's own z_err. Same maths as p_cat_pointwise."""

    def scan_body(carry, chunk):
        sum_zw_sw, sum_sw = carry
        c_ra, c_dec, c_z, c_z_err, c_valid = chunk

        # real per-galaxy z_err used directly
        z_weight = jnp.exp(-0.5 * ((z - c_z) / c_z_err) ** 2) / (
            jnp.sqrt(2.0 * jnp.pi) * c_z_err
        )
        z_weight = z_weight * dVcdz_at_z(cosmo_lambdas, jnp.atleast_1d(z))[0]

        sep = angular_separation_from_LOS(c_ra, c_dec, ra, dec)
        sky_weight = jnp.exp(-0.5 * (sep / sky_bw_rad) ** 2)
        sky_weight = sky_weight * c_valid

        return (sum_zw_sw + jnp.sum(z_weight * sky_weight),
                sum_sw + jnp.sum(sky_weight)), None

    init = (0.0, 0.0)
    (sum_zw_sw, sum_sw), _ = jax.lax.scan(
        scan_body, init,
        (gal_ra_chunks, gal_dec_chunks, gal_z_chunks, gal_z_err_chunks, valid_mask_chunks)
    )

    MIN_SKY_SUPPORT = 1e-6
    raw_density = sum_zw_sw / jnp.maximum(sum_sw, 1e-300)
    return jnp.where(sum_sw > MIN_SKY_SUPPORT, raw_density, 0.0)


def p_gal_pointwise_chunked_v2(ra, dec, z, cosmo_lambdas, completeness_obj,
                                gal_ra_chunks, gal_dec_chunks, gal_z_chunks,
                                gal_z_err_chunks, valid_mask_chunks,
                                sky_bw_rad=0.02):
    """p_gal = fR * p_cat + (1 - P_compl) * p_bkg at one (ra, dec, z).
    This is the function the pipeline calls."""
    p_cat = p_cat_pointwise_chunked_v2(
        ra, dec, z, cosmo_lambdas,
        gal_ra_chunks, gal_dec_chunks, gal_z_chunks, gal_z_err_chunks, valid_mask_chunks,
        sky_bw_rad,
    )
    fR = completeness_obj.fR(cosmo_lambdas)
    P_compl = completeness_obj.P_compl(jnp.atleast_1d(z))[0]
    p_bkg = completeness_obj.p_bkg(cosmo_lambdas, jnp.atleast_1d(z))[0]
    return fR * p_cat + (1.0 - P_compl) * p_bkg
