"""
FULLY SELF-CONTAINED joint pipeline: strain (jimgw) + galaxy-catalog
(pointwise, mock MICE, full-sky) + real O1-O4b selection function + H0.

Merges GW150914_nss_only3.py's strain setup (unchanged) with the
CHIMERA-side pieces built and validated across this project. Run this
single file top-to-bottom; drops into an interactive prompt at the end
(if run with `python -i`) with everything needed for sanity_check() and,
eventually, blackjax.nss already in memory.

*** FIX THESE PATHS FOR YOUR ENVIRONMENT BEFORE RUNNING ***
  - H1_STRAIN_FILE / L1_STRAIN_FILE: wherever your GW150914 strain files
    actually are (not yet confirmed on Tursa in this session -- these are
    placeholders copied from the original GW150914_nss_only3.py, which
    assumed they sat in the working directory).
  - SENSITIVITY_FILE: relative path assumes you run this from gw_data/.
  - GALAXY_CATALOG_FILE: absolute path, confirmed on Tursa (CHIMERA_GPU/data/).
"""

import argparse
import os
import jax
import jax.numpy as jnp
import numpy as np
import h5py
jax.config.update("jax_enable_x64", True)

# ============================================================
# PATHS -- confirm/fix before running
# ============================================================
SENSITIVITY_FILE = "data/injections/mixture-semi_o1_o2-real_o3_o4a_o4b-cartesian_spins_20260410130052UTC-clipped.hdf"
GPS_EVENT = 1126259462.4  # GW150914

# ============================================================
# OVERRIDE: pick strain files + GPS time based on EVENT_NAME (env var,
# defaults to GW150914 so nothing breaks if unset).
# ============================================================
import os as _os
import glob as _glob
import json as _json

EVENT_NAME = _os.environ.get("EVENT_NAME", "GW150914")
DATA_DIR = _os.environ.get("DATA_DIR", "data/strain/events")
_event_dir = _os.path.join(DATA_DIR, EVENT_NAME)


def _find_strain_file(event_dir, detector):
    pattern = _os.path.join(event_dir, detector, "*.hdf5")
    matches = _glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(
            f"No strain file found matching {pattern} -- has "
            f"download_gwtc.py / get_events.py been run for {EVENT_NAME}?"
        )
    if len(matches) > 1:
        print(f"WARNING: multiple strain files found for {detector} under "
              f"{event_dir}, using the first: {matches[0]}")
    return matches[0]


_metadata_path = _os.path.join(_event_dir, "metadata.json")
if not _os.path.exists(_metadata_path):
    raise FileNotFoundError(
        f"{_metadata_path} not found -- has download_gwtc.py / "
        f"get_events.py been run for {EVENT_NAME}?"
    )
with open(_metadata_path) as _f:
    _metadata = _json.load(_f)

GPS_EVENT = _metadata["gps"]

# ALL THREE detectors are now optional (was: H1/L1 mandatory, only V1
# optional) -- some real events are missing H1 or L1 too, e.g.
# GW190425 was observed only by L1+V1 (H1 was offline for maintenance
# at the time -- confirmed via metadata.json's missing_detectors field,
# not a download bug). Requires at least 2 detectors to proceed, since
# sky localization needs at least 2.
_STRAIN_FILES = {}
_available_ifo_names = []

for _det_name in ["H1", "L1", "V1"]:
    try:
        _STRAIN_FILES[_det_name] = _find_strain_file(_event_dir, _det_name)
        _available_ifo_names.append(_det_name)
    except FileNotFoundError:
        pass

if len(_available_ifo_names) < 2:
    raise RuntimeError(
        f"{EVENT_NAME}: only {len(_available_ifo_names)} detector(s) available "
        f"({_available_ifo_names}) -- need at least 2 for sky localization. "
        f"Cannot analyze this event with this pipeline as currently built."
    )

print(f"EVENT_NAME={EVENT_NAME}: GPS={GPS_EVENT}, available detectors: {_available_ifo_names}")
for _det_name in _available_ifo_names:
    print(f"  {_det_name}: {_STRAIN_FILES[_det_name]}")
missing = [d for d in ["H1", "L1", "V1"] if d not in _available_ifo_names]
if missing:
    print(f"  (missing: {missing} -- not necessarily an error, e.g. detector "
          f"offline for maintenance at the time)")


# ============================================================
# jimgw imports (unchanged from GW150914_nss_only3.py)
# ============================================================
from gwpy.timeseries import TimeSeries

from jimgw.core.prior import (
    CombinePrior, CosinePrior, PowerLawPrior, SinePrior, UniformPrior,
    UniformSpherePrior,
)
from jimgw.core.single_event.data import Data
from jimgw.core.single_event.detector import get_H1, get_L1, get_V1
from jimgw.core.transforms import BoundToUnbound
from jimgw.core.single_event.likelihood import HeterodynedPhaseMarginalizedLikelihoodFD
from jimgw.core.single_event.transforms import (
    DistanceToSNRWeightedDistanceTransform,
    GeocentricArrivalPhaseToDetectorArrivalPhaseTransform,
    GeocentricArrivalTimeToDetectorArrivalTimeTransform,
    MassRatioToSymmetricMassRatioTransform,
    SkyFrameToDetectorFrameSkyPositionTransform,
    SphereSpinToCartesianSpinTransform,
)
from jimgw.core.single_event.utils import Mc_q_to_m1_m2
from jimgw.core.single_event.waveform import RippleIMRPhenomPv2

# ============================================================
# CHIMERA + our own pieces
# ============================================================
from CHIMERA.cosmo import flrw, z_from_dGW, ddLdz_at_z
from CHIMERA.mass import plp, p_m1m2
from CHIMERA.rate import madau_dickinson, merger_rate
from CHIMERA.population import population
from CHIMERA.selection_function import selection_function
from CHIMERA.data import theta_inj_det, theta_src
from CHIMERA.catalog.completeness import dVdz_completeness

from pointwise_catalog import load_full_catalog_as_jax, _pad_galaxy_arrays_v2, p_gal_pointwise_chunked_v2
from sensitivity_selector import SensitivityData


# ============================================================
# 1. PRIOR + TRANSFORMS -- unchanged from GW150914_nss_only3.py,
#    with H0 added to the LIST before CombinePrior() (verified pattern)
# ============================================================
M_c_min, M_c_max = 2.0, 100.0  # widened -- GW151226 (8.9) and GW170608 (7.9) fell below the old 10.0 floor
q_min, q_max = 0.125, 1.0
H0_MIN, H0_MAX = 50.0, 150.0  # widened per request


def build_prior() -> CombinePrior:
    prior = []
    Mc_prior = UniformPrior(M_c_min, M_c_max, parameter_names=["M_c"])
    q_prior = UniformPrior(q_min, q_max, parameter_names=["q"])
    prior.extend([Mc_prior, q_prior])
    prior.extend([
        UniformSpherePrior(parameter_names=["s1"]),
        UniformSpherePrior(parameter_names=["s2"]),
        SinePrior(parameter_names=["iota"]),
    ])
    prior.extend([
        PowerLawPrior(1.0, 10000.0, 2.0, parameter_names=["d_L"]),  # widened -- GW170729 (2840 Mpc) exceeded the old 2000 Mpc ceiling
        UniformPrior(-0.05, 0.05, parameter_names=["t_c"]),
        UniformPrior(0.0, 2 * jnp.pi, parameter_names=["phase_c"]),
        UniformPrior(0.0, jnp.pi, parameter_names=["psi"]),
        UniformPrior(0.0, 2 * jnp.pi, parameter_names=["ra"]),
        CosinePrior(parameter_names=["dec"]),
    ])
    # H0 added HERE, to the list, before wrapping -- verified pattern
    # (avoids needing to introspect CombinePrior internals; see chat)
    prior.append(UniformPrior(H0_MIN, H0_MAX, parameter_names=["H0"]))
    return CombinePrior(prior)


def build_transforms(gps_time, ifos):
    sample_transforms = [
        DistanceToSNRWeightedDistanceTransform(gps_time=gps_time, ifos=ifos),
        GeocentricArrivalPhaseToDetectorArrivalPhaseTransform(gps_time=gps_time, ifo=ifos[0]),
        GeocentricArrivalTimeToDetectorArrivalTimeTransform(gps_time=gps_time, ifo=ifos[0]),
        SkyFrameToDetectorFrameSkyPositionTransform(gps_time=gps_time, ifos=ifos),
        BoundToUnbound(name_mapping=(["M_c"], ["M_c_unbounded"]), original_lower_bound=M_c_min, original_upper_bound=M_c_max),
        BoundToUnbound(name_mapping=(["q"], ["q_unbounded"]), original_lower_bound=q_min, original_upper_bound=q_max),
        BoundToUnbound(name_mapping=(["s1_phi"], ["s1_phi_unbounded"]), original_lower_bound=0.0, original_upper_bound=2 * jnp.pi),
        BoundToUnbound(name_mapping=(["s2_phi"], ["s2_phi_unbounded"]), original_lower_bound=0.0, original_upper_bound=2 * jnp.pi),
        BoundToUnbound(name_mapping=(["iota"], ["iota_unbounded"]), original_lower_bound=0.0, original_upper_bound=jnp.pi),
        BoundToUnbound(name_mapping=(["s1_theta"], ["s1_theta_unbounded"]), original_lower_bound=0.0, original_upper_bound=jnp.pi),
        BoundToUnbound(name_mapping=(["s2_theta"], ["s2_theta_unbounded"]), original_lower_bound=0.0, original_upper_bound=jnp.pi),
        BoundToUnbound(name_mapping=(["s1_mag"], ["s1_mag_unbounded"]), original_lower_bound=0.0, original_upper_bound=1.0),
        BoundToUnbound(name_mapping=(["s2_mag"], ["s2_mag_unbounded"]), original_lower_bound=0.0, original_upper_bound=1.0),
        BoundToUnbound(name_mapping=(["phase_det"], ["phase_det_unbounded"]), original_lower_bound=0.0, original_upper_bound=2 * jnp.pi),
        BoundToUnbound(name_mapping=(["psi"], ["psi_unbounded"]), original_lower_bound=0.0, original_upper_bound=jnp.pi),
        BoundToUnbound(name_mapping=(["zenith"], ["zenith_unbounded"]), original_lower_bound=0.0, original_upper_bound=jnp.pi),
        BoundToUnbound(name_mapping=(["azimuth"], ["azimuth_unbounded"]), original_lower_bound=0.0, original_upper_bound=2 * jnp.pi),
        # H0 added HERE -- same pattern as M_c/q, kept unconstrained during NS
        BoundToUnbound(name_mapping=(["H0"], ["H0_unbounded"]), original_lower_bound=H0_MIN, original_upper_bound=H0_MAX),
    ]
    likelihood_transforms = [
        MassRatioToSymmetricMassRatioTransform,
        SphereSpinToCartesianSpinTransform("s1"),
        SphereSpinToCartesianSpinTransform("s2"),
    ]
    return sample_transforms, likelihood_transforms


def prepare_ref_params(ref_param: dict, likelihood_transforms):
    for transform in reversed(likelihood_transforms):
        ref_param = transform.forward(ref_param)
    return ref_param


# ============================================================
# 2. STRAIN DATA + LIKELIHOOD -- unchanged from GW150914_nss_only3.py
# ============================================================
print("Loading strain data and building likelihood...")

gps = GPS_EVENT
start = gps - 2
end = gps + 2
psd_start = gps - 2048
psd_end = gps + 2048
fmin = 20.0
fmax = 1024

_DETECTOR_GETTERS = {"H1": get_H1, "L1": get_L1, "V1": get_V1}
ifos = [_DETECTOR_GETTERS[name]() for name in _available_ifo_names]

import h5py as _h5py

def load_gwosc_strain(fname):
    with _h5py.File(fname, "r") as f:
        strain = f["strain/Strain"][()]
        dt = f["strain/Strain"].attrs["Xspacing"]
        gps_start = f["meta/GPSstart"][()]
    from gwpy.timeseries import TimeSeries as _TS
    return _TS(strain, t0=gps_start, dt=dt)

ts_dict = {name: load_gwosc_strain(_STRAIN_FILES[name]) for name in _available_ifo_names}

for ifo in ifos:
    full_data = ts_dict[ifo.name]
    signal_ts = full_data.crop(start, end)

    import numpy as _np
    if _np.isnan(signal_ts.value).any():
        raise ValueError(
            f"{ifo.name}: NaN found in the actual on-source signal window "
            f"[{start}, {end}] -- this event's strain data is genuinely "
            f"corrupted, not just a PSD-estimation gap. Do not proceed."
        )

    data = Data(td=signal_ts.value, delta_t=1.0 / signal_ts.sample_rate.value,
                epoch=signal_ts.t0.value, name=ifo.name)
    ifo.set_data(data)

    psd_ts = full_data.crop(psd_start, psd_end)

    psd_vals = psd_ts.value
    nan_mask = _np.isnan(psd_vals)
    if nan_mask.any():
        print(f"  WARNING [{ifo.name}]: {nan_mask.sum()} NaN samples "
              f"({100*nan_mask.mean():.1f}%) in PSD window -- linearly "
              f"interpolating over the gap (pragmatic fix, not rigorous)")
        good_idx = _np.where(~nan_mask)[0]
        bad_idx = _np.where(nan_mask)[0]
        psd_vals = psd_vals.copy()
        psd_vals[bad_idx] = _np.interp(bad_idx, good_idx, psd_vals[good_idx])
        psd_ts = type(psd_ts)(psd_vals, t0=psd_ts.t0, dt=psd_ts.dt, unit=psd_ts.unit)

    psd_data = Data(td=psd_ts.value, delta_t=1.0 / psd_ts.sample_rate.value,
                     epoch=psd_ts.t0.value, name=ifo.name)
    psd_fftlength = data.duration / data.delta_t
    ifo.set_psd(psd_data.to_psd(nperseg=psd_fftlength))

waveform = RippleIMRPhenomPv2(f_ref=20)
prior = build_prior()
sample_transforms, likelihood_transforms = build_transforms(gps, ifos)

ref_param = {
    "M_c": 3.10497857e01, "eta": 0.15874815,
    "s1_theta": 3.04854781e-01, "s1_phi": 2.82720199e00,
    "s2_theta": 4.92774588e-01, "s2_phi": 2.55345319e00,
    "s1_mag": 0.5, "s2_mag": 0.5,
    "d_L": 5.47223231e02, "t_c": 1.29378808e-02, "phase_c": 3.30994042e00,
    "iota": 1.17146435, "psi": 3.41074151e-02,
    "ra": 2.55345319e00, "dec": -1.26006121,
}
# ============================================================
# OVERRIDE: replace the hand-typed ref_param dict above with the real
# published GWOSC value for GW150914, loaded via event_ref_params.py.
# Runs after the dict above and replaces `ref_param` before anything
# downstream uses it -- nothing above needs to be deleted.
# ============================================================
from event_ref_params import load_ref_params_offline, to_pipeline_seed

_raw_ref_params = load_ref_params_offline([EVENT_NAME], data_dir=DATA_DIR)
ref_param = to_pipeline_seed(_raw_ref_params[EVENT_NAME], event=EVENT_NAME)

from jimgw.core.single_event.utils import eta_to_q
if "q" not in ref_param and "eta" in ref_param:
    ref_param["q"] = float(eta_to_q(ref_param["eta"]))
    ref_param.pop("eta")

ref_param_original = dict(ref_param)  # NOW has q (not eta) -- matches sample_transforms' expectations

ref_param = prepare_ref_params(dict(ref_param_original), likelihood_transforms)  # separate copy, transformed for likelihood constructor only

likelihood = HeterodynedPhaseMarginalizedLikelihoodFD(
    ifos, waveform=waveform, trigger_time=gps, f_min=fmin, f_max=fmax,
    n_bins=256, prior=prior, sample_transforms=sample_transforms,
    likelihood_transforms=likelihood_transforms, ref_params=ref_param,
    popsize=10, n_steps=100,
)

print("Strain likelihood ready.")


def sample_to_unbound(x):
    for t in sample_transforms:
        x = jax.vmap(t.forward)(x)
    return x


def unbound_to_sample(x):
    for t in reversed(sample_transforms):
        x, _ = t.inverse(x)
    return x


# ============================================================
# 3. REAL selection function (validated: N_exp = 1.295 on O1, see chat)
# ============================================================
print("Loading real sensitivity data...")

sd = SensitivityData(SENSITIVITY_FILE)
inj = sd.for_event(GPS_EVENT)

m1_src_inj = np.asarray(inj["mass1_source"])
m2_src_inj = np.asarray(inj["mass2_source"])
z_inj = np.asarray(inj["redshift"])
dL_inj = np.asarray(inj["luminosity_distance"]) * 1e-3  # Mpc -> Gpc, matching event-side _MPC_TO_GPC convention
weights_inj = np.asarray(inj["weights"])
lnpdraw_inj = np.asarray(inj["lnpdraw_mass_spin_z"])

m1det_inj = m1_src_inj * (1.0 + z_inj)
m2det_inj = m2_src_inj * (1.0 + z_inj)
p_draw_inj = np.exp(lnpdraw_inj) / weights_inj

theta_inj = theta_inj_det(
    m1det=jnp.asarray(m1det_inj), m2det=jnp.asarray(m2det_inj),
    dL=jnp.asarray(dL_inj), p_draw=jnp.asarray(p_draw_inj),
)
from run_inj_correction import resolve_run_and_N_inj_direct
N_inj_corrected, _note, _run = resolve_run_and_N_inj_direct(GPS_EVENT, SENSITIVITY_FILE)
sel_fcn = selection_function(theta_inj, N_inj=N_inj_corrected)
print(f"Real selection function built (run={inj['run']}, n_detected={inj['n_detected']}).")

# ============================================================
# 4. Mock galaxy catalog (MICE), full-sky, no shortlisting
# ============================================================
print("Loading REAL galaxy catalog (GLADE+)...")

import pandas as pd
_glade = pd.read_hdf("data/glade/glade_plus_clean.h5", key="galaxies")
gal_ra_deg = _glade["RA"].to_numpy()
gal_dec_deg = _glade["Dec"].to_numpy()
gal_z = _glade["z_helio"].to_numpy()
gal_z_err_real = _glade["z_err"].to_numpy()  # real per-galaxy uncertainty -- NOT yet used below,
# see note: p_gal_pointwise currently only accepts one scalar Z_ERR_FRAC for all galaxies.
# Using the real per-galaxy gal_z_err_real properly requires modifying p_cat_pointwise's
# z_err formula -- flagged as a follow-up, not done here. This first test uses a single
# representative scalar instead (median z_err/(1+z) over this GLADE+ subset).
_z_err_frac_estimate = float(np.median(gal_z_err_real / (1.0 + gal_z)))
print(f"NOTE: using placeholder scalar z_err_frac={_z_err_frac_estimate:.5f} "
      f"(median over real per-galaxy values) -- NOT yet using true per-galaxy z_err.")

gal_ra_rad, gal_dec_rad, gal_z_jax = load_full_catalog_as_jax(gal_ra_deg, gal_dec_deg, gal_z)
print(f"Loaded {len(gal_ra_deg)} real GLADE+ galaxies.")

CHUNK_SIZE = globals().get('CHUNK_SIZE', 50_000)
gal_z_err_jax = jnp.asarray(gal_z_err_real)
gal_ra_chunks, gal_dec_chunks, gal_z_chunks, gal_z_err_chunks, valid_mask_chunks = _pad_galaxy_arrays_v2(
    gal_ra_rad, gal_dec_rad, gal_z_jax, gal_z_err_jax, CHUNK_SIZE
)

SKY_BW_RAD = np.radians(0.11)  # UNVERIFIED free parameter -- see pointwise_catalog.py
Z_ERR_FRAC = _z_err_frac_estimate
# Provisional completeness range covering GLADE+'s real coverage (NOT MICE's [0.073,1.3] --
# that was specific to the mock catalog's own designed completeness window). This step-function
# placeholder should be replaced with the Schechter-based homogeneous_completeness model
# discussed separately -- this is a first-pass approximation, not the final version.
from schechter_completeness_class import schechter_completeness
completeness_obj = schechter_completeness("data/glade/schechter_completeness.npz")

# ============================================================
# 5. Population template
# ============================================================
_cosmo_template = flrw(H0=70.0, Om0=0.3065, z_max=1.5)
_mass_template = plp(m_low=5.1, m_high=87.0, lambda_peak=0.039, alpha=3.4,
                      beta=1.1, delta_m=4.8, mu_g=34.0, sigma_g=3.6)
_rate_template = madau_dickinson(gamma=2.7, kappa=3.0, zp=2.0)
population_template = population(
    _cosmo_template, _mass_template, _rate_template,
    R0=1.0, gal_cat=None, Tobs=1.0, scale_free=True,
)

_MPC_TO_GPC = 1.0e-3


def Mc_q_to_m1m2_det(M_c, q):
    return Mc_q_to_m1_m2(M_c, q)


# ============================================================
# 6. THE JOINT LIKELIHOOD
# ============================================================

def joint_log_prior(x):
    transform_jacobian = 0.0
    x_phys = dict(x)
    for transform in reversed(sample_transforms):
        x_phys, jacobian = transform.inverse(x_phys)
        transform_jacobian += jacobian
    return prior.log_prob(x_phys) + transform_jacobian


def joint_loglikelihood(x):
    x_phys = dict(x)
    for transform in reversed(sample_transforms):
        x_phys, _ = transform.inverse(x_phys)

    x_for_strain = dict(x_phys)
    for transform in reversed(likelihood_transforms):
        x_for_strain = transform.forward(x_for_strain)
    logL_gw = likelihood.evaluate(x_for_strain, None)

    m1det, m2det = Mc_q_to_m1m2_det(x_phys["M_c"], x_phys["q"])
    dL_gpc = x_phys["d_L"] * _MPC_TO_GPC
    ra = x_phys["ra"]
    dec = x_phys["dec"]

    cosmo_lambdas = population_template.cosmo.update(H0=x_phys["H0"])
    z = z_from_dGW(cosmo_lambdas, jnp.atleast_1d(dL_gpc))[0]

    m1src = m1det / (1.0 + z)
    m2src = m2det / (1.0 + z)
    th_src = theta_src(m1src=jnp.atleast_1d(m1src), m2src=jnp.atleast_1d(m2src), z=jnp.atleast_1d(z))

    pop_lambdas = population_template.update(H0=x_phys["H0"])

    p_gal = p_gal_pointwise_chunked_v2(
        ra, dec, z, cosmo_lambdas, completeness_obj,
        gal_ra_chunks, gal_dec_chunks, gal_z_chunks, gal_z_err_chunks, valid_mask_chunks,
        sky_bw_rad=SKY_BW_RAD,
    )

    p_mass = p_m1m2(pop_lambdas.mass, th_src)[0]
    p_rate = merger_rate(pop_lambdas.rate, jnp.atleast_1d(z))[0] / (1.0 + z)
    dNdtheta = pop_lambdas.R0 * p_mass * p_gal * p_rate
    jacobian = jnp.abs(ddLdz_at_z(cosmo_lambdas, th_src))[0] * (1.0 + z) ** 2
    dNdtheta = dNdtheta / jacobian

    N_exp = sel_fcn.N_exp(pop_lambdas)
    log_pop = jnp.log(jnp.maximum(dNdtheta, 1e-300)) - jnp.log(jnp.maximum(N_exp, 1e-300))

    return logL_gw + log_pop


def sanity_check():
    x_test = dict(ref_param_original)
    x_test["H0"] = 70.0
    x_test_unbound = sample_to_unbound({k: jnp.atleast_1d(v) for k, v in x_test.items()})
    x_test_unbound = {k: v[0] for k, v in x_test_unbound.items()}

    lp = joint_log_prior(x_test_unbound)
    ll = joint_loglikelihood(x_test_unbound)
    print(f"log_prior = {lp}")
    print(f"joint logL = {ll}")
    assert jnp.isfinite(lp), "log_prior is not finite -- STOP"
    assert jnp.isfinite(ll), "joint loglikelihood is not finite -- STOP"
    print("PASSED basic finiteness check. Next: manually nudge d_L, H0, ra/dec")
    print("independently and confirm each changes the result as expected.")
    return x_test_unbound


print("\nSetup complete. Run sanity_check() to test the pipeline at one point.")
# ============================================================
# 7. ACTUAL SAMPLING -- blackjax.nss, same pattern as GW150914_nss_only3.py,
#    now pointed at joint_log_prior / joint_loglikelihood.
# ============================================================

def run_nested_sampling(n_live=200, rng_seed=0):
    import blackjax
    from tqdm import tqdm

    n_dims = len(prior.parameter_names)
    n_delete = n_live // 2
    num_mcmc_steps = 1 * n_dims

    nested_sampler = blackjax.nss(
        logprior_fn=joint_log_prior,
        loglikelihood_fn=joint_loglikelihood,
        num_delete=n_delete,
        num_inner_steps=num_mcmc_steps,
    )

    @jax.jit
    def one_step(carry, xs):
        state, k = carry
        k, subk = jax.random.split(k, 2)
        state, dead_point = nested_sampler.step(subk, state)
        return (state, k), dead_point

    rng_key = jax.random.PRNGKey(rng_seed)
    rng_key, init_key = jax.random.split(rng_key, 2)
    initial_particles = prior.sample(init_key, n_live)
    initial_particles = sample_to_unbound(initial_particles)

    print(f"Initializing NS with n_live={n_live}, n_dims={n_dims}, n_delete={n_delete}, num_mcmc_steps={num_mcmc_steps}...")
    state = nested_sampler.init(initial_particles)

    print("Compiling + running first step (slow first time)...")
    (state, rng_key), _ = one_step((state, rng_key), None)
    jax.block_until_ready(state.logZ)
    print("First step done. Starting main NS loop...")

    dead = []
    with tqdm(desc="NSS Dead points", unit=" dead points") as pbar:
        while not state.logZ_live - state.logZ < -3:
            (state, rng_key), dead_info = one_step((state, rng_key), None)
            dead.append(dead_info)
            pbar.update(n_delete)

    samples = blackjax.ns.utils.finalise(state, dead)
    print(f"NS finished. log(Z) = {float(samples.loglikelihood.max()):.2f}")
    return samples, state


def samples_to_physical(samples):
    unbounded = jax.vmap(unbound_to_sample)(samples.particles)
    return {k: np.asarray(v) for k, v in unbounded.items()}


def build_nested_samples_dataframe(samples, physical):
    """Wrap raw blackjax nested-sampling dead points into a properly
    weighted anesthetic.NestedSamples object. This is the missing step
    identified in chat -- samples_to_physical() alone returns raw
    parameter VALUES with no weighting; nested-sampling dead points are
    NOT equally weighted, so any histogram/KDE/quantile built directly
    from samples_to_physical()'s output (e.g. physical['H0']) would be
    wrong. anesthetic.NestedSamples computes the correct nested-sampling
    weights internally from logL/logL_birth (same pattern as the
    existing GW150914_blackjax.py reference script). Use THIS object
    (not raw physical[...]) for any posterior statistic, plot, or
    later combination with another event's posterior.

    Usage after run_nested_sampling():
        samples, state = run_nested_sampling(n_live=200)
        physical = samples_to_physical(samples)
        nss_df = build_nested_samples_dataframe(samples, physical)
        nss_df['H0']              # weighted H0 posterior column
        nss_df.plot_1d('H0')      # weight-aware plot
    """
    import anesthetic
    return anesthetic.NestedSamples(
        data=physical,
        logL=samples.loglikelihood,
        logL_birth=samples.loglikelihood_birth,
    )


print("\nSetup complete for sampling. Run:")
print("  samples, state = run_nested_sampling(n_live=200)")
print("  physical = samples_to_physical(samples)")
print("  print(physical['H0'])")
