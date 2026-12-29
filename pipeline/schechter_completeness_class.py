"""
schechter_completeness_class.py -- the catalogue completeness used in p_gal.

Reads data/glade/schechter_completeness.npz (made by
data_prep/build_schechter_completeness.py) and gives the three things
pointwise_catalog.p_gal_pointwise_chunked_v2 needs:
    .fR(cosmo_lambdas)        completeness fraction (normalised volume integral)
    .P_compl(z)               completeness at redshift z
    .p_bkg(cosmo_lambdas, z)  background term for missing galaxies (dVc/dz, normalised)
Same formulas as CHIMERA's homogeneous_completeness (whose own class has a
self.nmasks bug, so it is rebuilt here).

*** KNOWN ISSUE 0 (KNOWN_ISSUES.md) -- NOT FIXED ***
The npz's sigmoid has z0 = 11,132,288 and width = 3,120,412, so P_compl(z)
is ~0.97 at every redshift and the background term hardly contributes.
"""
import numpy as np
import jax.numpy as jnp
from CHIMERA.population.cosmo import dVcdz_at_z
from CHIMERA.utils.math import trapz
class schechter_completeness(object):
    def __init__(self, npz_path="data/glade/schechter_completeness.npz"):
        data = np.load(npz_path)
        self.z_centers = jnp.asarray(data["z_centers"])
        self.completeness_vals = jnp.asarray(data["completeness"])
        self.z_min = float(self.z_centers.min())
        self.z_max = float(self.z_centers.max())

        sigmoid_z0 = float(data["sigmoid_z0"]) if "sigmoid_z0" in data else float("nan")
        sigmoid_width = float(data["sigmoid_width"]) if "sigmoid_width" in data else float("nan")
        if sigmoid_z0 == sigmoid_z0 and sigmoid_width == sigmoid_width:  # not NaN
            self.sigmoid_z0 = sigmoid_z0
            self.sigmoid_width = sigmoid_width
        else:
            self.sigmoid_z0 = None
            self.sigmoid_width = None

    def P_compl(self, zgrids):
        """P_compl(z) from the fitted sigmoid 1/(1+exp((z-z0)/width)), smooth
        so p_gal has no jump where the catalogue runs out (added 28 Aug 2026).
        If the npz has no valid sigmoid (NaN), the binned table is
        interpolated instead (0 outside its range)."""
        zgrids = jnp.atleast_1d(zgrids)
        if self.sigmoid_z0 is not None:
            return 1.0 / (1.0 + jnp.exp((zgrids - self.sigmoid_z0) / self.sigmoid_width))
        return jnp.interp(zgrids, self.z_centers, self.completeness_vals,
                           left=0.0, right=0.0)
    def p_bkg(self, cosmo_lambdas, z, distances=None, normalized=True):
        """Background term: dVc/dz(z), as in CHIMERA's dVdz_completeness.p_bkg.

        normalized=True (default, added 28 Aug 2026) divides by the integral of
        dVc/dz over the table's z range -- the same reference volume fR uses.
        Without it, raw p_bkg and fR*p_cat were on different scales and p_gal
        jumped ~12x where P_compl drops. This is a practical choice, not derived
        from the Tagliazucchi et al. 2025 formula."""
        raw = dVcdz_at_z(cosmo_lambdas, jnp.atleast_1d(z), distances=distances)
        if normalized:
            z_grid = self.z_centers
            denominator = trapz(dVcdz_at_z(cosmo_lambdas, z_grid), z_grid)
            return raw / denominator
        return raw
    def fR(self, cosmo_lambdas, normalized=True):
        """fR = integral of P_compl(z) dVc/dz dz over the table's z range.

        normalized=True (default, added 27 Aug 2026) divides by the integral of
        dVc/dz alone, so fR is a fraction (0-1). The raw volume changed ~343x
        across the H0 prior and caused a strong low-H0 bias.
        Note: this uses the binned table, not the sigmoid used by P_compl."""
        z_grid = self.z_centers
        p_compl_vals = self.completeness_vals
        p_bkg_vals = dVcdz_at_z(cosmo_lambdas, z_grid)
        integrand = p_compl_vals * p_bkg_vals
        numerator = trapz(integrand, z_grid)
        if normalized:
            denominator = trapz(p_bkg_vals, z_grid)
            return numerator / denominator
        return numerator
