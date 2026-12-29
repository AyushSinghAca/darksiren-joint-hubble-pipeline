"""
event_ref_params.py -- reference ("seed") parameters for each GW event.

Two uses:
 1. Data preparation, LOGIN node (needs internet). Normally run for you by
    get_events.py (step 5). By hand, from the repo's top folder:
        python data_prep/event_ref_params.py --debug-one GW150914   # raw GWOSC answer
        python data_prep/event_ref_params.py --prefetch --auto-discover
        python data_prep/event_ref_params.py --check-offline --auto-discover
    --prefetch writes data/strain/events/<event>/ref_params.json for every
    event that has none yet (--force to redo).
 2. Inside the pipeline, compute node (no internet): the pipeline imports
    this module and only READS the ref_params.json files.

What ref_params.json holds: GWOSC's published point estimates (source-frame
masses, d_L, chi_eff, chirp mass if published). Every field is labelled in
field_sources: "published", "derived" (M_c / eta computed from m1, m2), or a
"not_reported_*" label with value null. Nothing is invented in the file.

Generic values for the missing fields (PIPELINE_SEED_DEFAULTS: small spins,
iota = pi/2, ra = 1.5, dec = -0.3, d_L = 1000 Mpc, ...) are filled in only by
to_pipeline_seed(), at run time, and logged. They only give the starting
reference waveform / sampler position; they are not priors.

GWOSC access: API v2 (default-parameters) is tried first; if it fails, the
older eventapi/json (v1, checked by hand on 25 Aug 2026 with GW150914) is
used. Which one served an event: raw_api_fields_found["api_version_used"] in
its ref_params.json. If GWOSC renames fields, edit only CANDIDATE_KEYS.
Catalogs: GWTC-1, GWTC-2.1, GWTC-3 confident (O1-O3 events only).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, asdict
from typing import Optional

import requests
import socket

# ------------------------------------------------------------------
# DNS workaround for gwosc.org (Aug 2026): gwosc.org's DNS sometimes failed
# (SERVFAIL, also via public resolvers) while the server itself was fine, so
# lookups of gwosc.org / www.gwosc.org are sent straight to GWOSC_KNOWN_IP;
# all other host names resolve normally. TLS certificate checks still use the
# host name, so this is safe. If fetches fail later, first try
# GWOSC_DNS_OVERRIDE_ENABLED = False; if DNS is still broken, get a fresh IP
# with `nslookup gwosc.org 8.8.8.8` and update GWOSC_KNOWN_IP.
# (download_gwtc.py has the same workaround, set there by environment variables.)

GWOSC_DNS_OVERRIDE_ENABLED = True
GWOSC_KNOWN_IP = "131.215.5.239"
_GWOSC_HOSTNAMES = {"gwosc.org", "www.gwosc.org"}
_original_getaddrinfo = socket.getaddrinfo


def _gwosc_patched_getaddrinfo(host, *args, **kwargs):
    if GWOSC_DNS_OVERRIDE_ENABLED and host in _GWOSC_HOSTNAMES:
        host = GWOSC_KNOWN_IP
    return _original_getaddrinfo(host, *args, **kwargs)


socket.getaddrinfo = _gwosc_patched_getaddrinfo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("event_ref_params")

GWOSC_EVENTAPI_BASE = "https://gwosc.org/eventapi/json"
DEFAULT_DATA_DIR = "data/strain/events"
REF_PARAMS_FILENAME = "ref_params.json"

# Catalogs to try, in order, when a plain event name (no catalog given)
# is looked up. Mirrors CATALOGS in the GWOSC downloader script.
CATALOGS_TO_TRY = ["GWTC-1-confident", "GWTC-2.1-confident", "GWTC-3-confident"]

# Candidate JSON key names for each physical quantity we need. The
# eventapi's exact key names should be confirmed with --debug-one before
# a large run -- if they differ, add/edit entries here only.
CANDIDATE_KEYS = {
    "mass_1_source": ["mass_1_source", "m1_source", "mass1_source"],
    "mass_2_source": ["mass_2_source", "m2_source", "mass2_source"],
    "luminosity_distance": ["luminosity_distance", "distance", "luminosity_distance_Mpc"],
    "chi_eff": ["chi_eff", "chi_effective"],
    "network_snr": ["network_matched_filter_snr", "network_snr"],
    "redshift": ["redshift", "z"],
    # Published point-estimate fields -- used DIRECTLY when present.
    # Nothing below this line is ever derived-and-relabeled as published.
    "chirp_mass_source": ["chirp_mass_source"],
    "symmetric_mass_ratio": ["symmetric_mass_ratio", "eta"],
    "iota": ["iota", "inclination"],
    "ra": ["ra", "right_ascension"],
    "dec": ["dec", "declination"],
    "psi": ["psi", "polarization"],
    "spin1_magnitude": ["spin1_magnitude", "a_1", "chi_1"],
    "spin2_magnitude": ["spin2_magnitude", "a_2", "chi_2"],
    "spin1_tilt": ["tilt_1", "spin1_tilt"],
    "spin2_tilt": ["tilt_2", "spin2_tilt"],
    "spin1_phi": ["phi_1", "spin1_phi"],
    "spin2_phi": ["phi_2", "spin2_phi"],
}

# Provenance labels used in field_sources. Only "published" or "derived"
# values ever appear as actual numbers in ref_params.json -- everything
# else is null with one of the "not_reported_*" labels attached.
SRC_PUBLISHED = "published"
SRC_DERIVED = "derived"
SRC_NOT_REPORTED_POINT = "not_reported_as_point_estimate"   # angles: iota/psi/ra/dec
SRC_NOT_REPORTED_SPIN = "not_reported_as_reference_value"    # component spins


@dataclass
class EventRefParamResult:
    event: str
    ref_params: dict
    field_sources: dict  # field_name -> "published" / "derived" / "not_reported_*"
    raw_api_fields_found: dict  # which CANDIDATE_KEYS actually matched, for auditing
    fetched_ok: bool
    error: Optional[str] = None


# ------------------------------------------------------------------
# Per-event file path helpers
# ------------------------------------------------------------------

def ref_params_path(event: str, data_dir: str = DEFAULT_DATA_DIR) -> str:
    return os.path.join(data_dir, event, REF_PARAMS_FILENAME)


def read_event_ref_params_file(event: str, data_dir: str = DEFAULT_DATA_DIR) -> Optional[dict]:
    path = ref_params_path(event, data_dir)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def write_event_ref_params_file(event: str, data_dir: str, result: EventRefParamResult):
    path = ref_params_path(event, data_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "w") as f:
        json.dump(asdict(result), f, indent=2)
    os.replace(tmp, path)  # atomic -- never leaves a half-written ref_params.json


# ------------------------------------------------------------------
# GWOSC fetching
# ------------------------------------------------------------------

def _get_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "event-ref-params-loader/1.0"})
    return s


def _find_first_matching_key(d: dict, candidates: list) -> Optional[float]:
    for k in candidates:
        if k in d and d[k] is not None:
            try:
                return float(d[k])
            except (TypeError, ValueError):
                continue
    return None


def _search_nested_for_params(obj) -> Optional[dict]:
    """The eventapi JSON nests the parameter dict a few levels down. Walk the
    tree and return the first dict that has both a mass_1_source-like and a
    luminosity_distance-like key, so the exact nesting does not matter.
    """
    if isinstance(obj, dict):
        has_mass = any(k in obj for k in CANDIDATE_KEYS["mass_1_source"])
        has_dist = any(k in obj for k in CANDIDATE_KEYS["luminosity_distance"])
        if has_mass and has_dist:
            return obj
        for v in obj.values():
            found = _search_nested_for_params(v)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _search_nested_for_params(item)
            if found is not None:
                return found
    return None


def fetch_raw_event_json_v1(session: requests.Session, event: str, catalog: str, debug: bool = False) -> Optional[dict]:
    """The eventapi/json endpoint -- CONFIRMED WORKING via a live request
    on Tursa (2026-08-25), returning correct published GW150914 values.
    Kept as the reliable fallback if fetch_event_parameters_v2 (below)
    doesn't pan out."""
    url = f"{GWOSC_EVENTAPI_BASE}/{catalog}/{event}"
    try:
        r = session.get(url, timeout=30)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        log.warning("  %s: v1 request to %s failed: %s", event, catalog, e)
        return None

    if debug:
        print(f"\n=== RAW v1 JSON for {event} from catalog {catalog} ===")
        print(json.dumps(data, indent=2)[:4000])
        print("=== (truncated at 4000 chars if longer) ===\n")

    return data


def fetch_event_parameters_v1(session: requests.Session, event: str, debug: bool = False) -> tuple:
    """Try each catalog in turn against the proven v1 eventapi. Returns
    (params_dict_or_None, catalog_used_or_None)."""
    for catalog in CATALOGS_TO_TRY:
        data = fetch_raw_event_json_v1(session, event, catalog, debug=debug)
        if not data:
            continue
        params = _search_nested_for_params(data)
        if params:
            return params, catalog
    return None, None


# ------------------------------------------------------------------
# GWOSC API v2 -- tried FIRST; any failure (network, unexpected format,
# missing fields) falls back to the v1 eventapi above.
#   GET /api/v2/events/{event}                               -> list of versions
#   GET /api/v2/event-versions/{event}-v{N}/default-parameters
#       -> {"results": [{"name": ..., "best": ..., ...}, ...]}
# Which API served each event: raw_api_fields_found["api_version_used"] in
# its ref_params.json.
# ------------------------------------------------------------------

GWOSC_API_V2_BASE = "https://gwosc.org/api/v2"


def fetch_event_versions_v2(session: requests.Session, event: str, debug: bool = False) -> Optional[list]:
    url = f"{GWOSC_API_V2_BASE}/events/{event}"
    try:
        r = session.get(url, params={"format": "json"}, timeout=30)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        log.warning("  %s: v2 events lookup failed: %s", event, e)
        return None

    if debug:
        print(f"\n=== RAW v2 /events/{event} ===")
        print(json.dumps(data, indent=2)[:2000])
        print("=== (truncated at 2000 chars if longer) ===\n")

    versions = data.get("versions") if isinstance(data, dict) else None
    return versions


def fetch_default_parameters_v2(session: requests.Session, event_version: str, debug: bool = False) -> Optional[dict]:
    url = f"{GWOSC_API_V2_BASE}/event-versions/{event_version}/default-parameters"
    try:
        r = session.get(url, params={"format": "json"}, timeout=30)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        log.warning("  %s: v2 default-parameters request failed: %s", event_version, e)
        return None

    if debug:
        print(f"\n=== RAW v2 /event-versions/{event_version}/default-parameters ===")
        print(json.dumps(data, indent=2)[:4000])
        print("=== (truncated at 4000 chars if longer) ===\n")

    results = data.get("results") if isinstance(data, dict) else None
    if not results or not isinstance(results, list):
        return None

    # Flatten [{"name": "chirp_mass_source", "best": 28.6, ...}, ...]
    # into {"chirp_mass_source": 28.6, ...} so it slots into the same
    # CANDIDATE_KEYS lookup used for the v1 path.
    flat = {}
    for item in results:
        if isinstance(item, dict) and "name" in item and "best" in item and item["best"] is not None:
            flat[item["name"]] = item["best"]
    return flat if flat else None


def fetch_event_parameters_v2(session: requests.Session, event: str, debug: bool = False) -> tuple:
    """Returns (params_dict_or_None, catalog_used_or_None). Picks the
    first catalog in CATALOGS_TO_TRY that has a matching version for
    this event, matching the same catalog-preference order as v1."""
    versions = fetch_event_versions_v2(session, event, debug=debug)
    if not versions:
        return None, None

    for catalog in CATALOGS_TO_TRY:
        match = None
        for v in versions:
            if isinstance(v, dict) and v.get("catalog") == catalog:
                match = v
                break
        if match is None:
            continue

        version_number = match.get("version")
        if version_number is None:
            continue

        event_version = f"{event}-v{version_number}"
        flat = fetch_default_parameters_v2(session, event_version, debug=debug)
        if flat:
            return flat, catalog

    return None, None


def fetch_event_parameters(session: requests.Session, event: str, debug: bool = False) -> tuple:
    """Try GWOSC API v2 first, fall back to the v1 eventapi if v2 fails for
    any reason. Returns (params_dict_or_None, catalog_used_or_None,
    api_version_used)."""
    params, catalog = fetch_event_parameters_v2(session, event, debug=debug)
    if params:
        if debug:
            print(f"  {event}: served by API v2 (catalog={catalog})")
        return params, catalog, "v2"

    if debug:
        print(f"  {event}: v2 unavailable/failed, falling back to v1")

    params, catalog = fetch_event_parameters_v1(session, event, debug=debug)
    if params:
        return params, catalog, "v1"

    return None, None, None



def build_ref_params_for_event(session: requests.Session, event: str, debug: bool = False) -> EventRefParamResult:
    """Published-value-first: use GWOSC's own point estimate for a field
    whenever it's present. Only fall back to a derived value (chirp mass
    from m1/m2) when no published field exists for it, and label that
    fallback "derived" explicitly. Never invent a value for a field
    GWOSC doesn't report a point estimate for (iota, psi, ra, dec,
    individual spin components) -- those are left as None with a
    provenance label explaining why, not filled with a guess.
    """
    field_sources = {}
    raw_found = {}

    params, catalog_used, api_version_used = fetch_event_parameters(session, event, debug=debug)

    if params is None:
        return EventRefParamResult(
            event=event, ref_params={}, field_sources={}, raw_api_fields_found={},
            fetched_ok=False, error="No matching parameter block found in any catalog",
        )

    m1 = _find_first_matching_key(params, CANDIDATE_KEYS["mass_1_source"])
    m2 = _find_first_matching_key(params, CANDIDATE_KEYS["mass_2_source"])
    d_L = _find_first_matching_key(params, CANDIDATE_KEYS["luminosity_distance"])
    chi_eff = _find_first_matching_key(params, CANDIDATE_KEYS["chi_eff"])
    chirp_mass_published = _find_first_matching_key(params, CANDIDATE_KEYS["chirp_mass_source"])
    eta_published = _find_first_matching_key(params, CANDIDATE_KEYS["symmetric_mass_ratio"])
    iota_published = _find_first_matching_key(params, CANDIDATE_KEYS["iota"])
    ra_published = _find_first_matching_key(params, CANDIDATE_KEYS["ra"])
    dec_published = _find_first_matching_key(params, CANDIDATE_KEYS["dec"])
    psi_published = _find_first_matching_key(params, CANDIDATE_KEYS["psi"])
    s1_mag_published = _find_first_matching_key(params, CANDIDATE_KEYS["spin1_magnitude"])
    s2_mag_published = _find_first_matching_key(params, CANDIDATE_KEYS["spin2_magnitude"])
    s1_tilt_published = _find_first_matching_key(params, CANDIDATE_KEYS["spin1_tilt"])
    s2_tilt_published = _find_first_matching_key(params, CANDIDATE_KEYS["spin2_tilt"])
    s1_phi_published = _find_first_matching_key(params, CANDIDATE_KEYS["spin1_phi"])
    s2_phi_published = _find_first_matching_key(params, CANDIDATE_KEYS["spin2_phi"])
    network_snr = _find_first_matching_key(params, CANDIDATE_KEYS["network_snr"])

    raw_found["mass_1_source"] = m1
    raw_found["mass_2_source"] = m2
    raw_found["luminosity_distance"] = d_L
    raw_found["chi_eff"] = chi_eff
    raw_found["chirp_mass_source"] = chirp_mass_published
    raw_found["symmetric_mass_ratio"] = eta_published
    raw_found["catalog_used"] = catalog_used
    raw_found["api_version_used"] = api_version_used
    raw_found["network_matched_filter_snr"] = network_snr

    if m1 is None or m2 is None:
        return EventRefParamResult(
            event=event, ref_params={}, field_sources={}, raw_api_fields_found=raw_found,
            fetched_ok=False,
            error="mass_1_source / mass_2_source not found under known key names -- "
                  "run with --debug-one to inspect raw JSON and fix CANDIDATE_KEYS",
        )

    # --- M_c: use the published chirp mass directly if GWOSC reports
    # one; only compute it from m1/m2 if it doesn't.
    if chirp_mass_published is not None:
        M_c = chirp_mass_published
        field_sources["M_c"] = SRC_PUBLISHED
    else:
        M_c = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
        field_sources["M_c"] = SRC_DERIVED

    # --- eta: GWOSC's eventapi does not publish symmetric mass ratio
    # directly (key checked here in case a future catalog adds it) --
    # almost always derived from the published masses.
    if eta_published is not None:
        eta = eta_published
        field_sources["eta"] = SRC_PUBLISHED
    else:
        eta = (m1 * m2) / (m1 + m2) ** 2
        field_sources["eta"] = SRC_DERIVED

    field_sources["mass_1_source"] = SRC_PUBLISHED
    field_sources["mass_2_source"] = SRC_PUBLISHED

    field_sources["d_L"] = SRC_PUBLISHED if d_L is not None else SRC_NOT_REPORTED_POINT
    field_sources["chi_eff"] = SRC_PUBLISHED if chi_eff is not None else SRC_NOT_REPORTED_POINT

    # --- Individual spin components: use ONLY if GWOSC publishes them
    # directly. Do NOT derive s1_mag/s2_mag/tilt from chi_eff -- chi_eff
    # is a mass-weighted combination of both spins along one axis and
    # does not fix either spin's magnitude or tilt individually.
    def _labeled(value, not_reported_label):
        return (value, SRC_PUBLISHED) if value is not None else (None, not_reported_label)

    s1_mag, field_sources["s1_mag"] = _labeled(s1_mag_published, SRC_NOT_REPORTED_SPIN)
    s2_mag, field_sources["s2_mag"] = _labeled(s2_mag_published, SRC_NOT_REPORTED_SPIN)
    s1_theta, field_sources["s1_theta"] = _labeled(s1_tilt_published, SRC_NOT_REPORTED_SPIN)
    s2_theta, field_sources["s2_theta"] = _labeled(s2_tilt_published, SRC_NOT_REPORTED_SPIN)
    s1_phi, field_sources["s1_phi"] = _labeled(s1_phi_published, SRC_NOT_REPORTED_SPIN)
    s2_phi, field_sources["s2_phi"] = _labeled(s2_phi_published, SRC_NOT_REPORTED_SPIN)

    iota, field_sources["iota"] = _labeled(iota_published, SRC_NOT_REPORTED_POINT)
    psi, field_sources["psi"] = _labeled(psi_published, SRC_NOT_REPORTED_POINT)
    ra, field_sources["ra"] = _labeled(ra_published, SRC_NOT_REPORTED_POINT)
    dec, field_sources["dec"] = _labeled(dec_published, SRC_NOT_REPORTED_POINT)

    # t_c / phase_c: GWOSC's catalog point-estimate page does not carry
    # these either (extrinsic/nuisance parameters, analysis-specific
    # rather than catalog-table quantities).
    field_sources["t_c"] = SRC_NOT_REPORTED_POINT
    field_sources["phase_c"] = SRC_NOT_REPORTED_POINT

    ref_params = {
        "M_c": M_c,
        "eta": eta,
        "mass_1_source": m1,
        "mass_2_source": m2,
        "chi_eff": chi_eff,
        "d_L": d_L,
        "s1_theta": s1_theta, "s1_phi": s1_phi,
        "s2_theta": s2_theta, "s2_phi": s2_phi,
        "s1_mag": s1_mag, "s2_mag": s2_mag,
        "t_c": None, "phase_c": None,
        "iota": iota, "psi": psi,
        "ra": ra, "dec": dec,
    }

    return EventRefParamResult(
        event=event, ref_params=ref_params, field_sources=field_sources,
        raw_api_fields_found=raw_found, fetched_ok=True, error=None,
    )


# ------------------------------------------------------------------
# Pipeline seed: fills genuinely-missing fields with documented generic
# defaults ONLY at the point of feeding the sampler -- never written
# back into ref_params.json, and never mislabeled as published/derived.
# ------------------------------------------------------------------

PIPELINE_SEED_DEFAULTS = {
    # Spin components: kept strictly INSIDE each bound, not on the
    # boundary. These feed a logit-style BoundToUnbound transform
    # (log(x/(1-x))-type), which diverges to -inf/nan exactly at 0 or
    # the bound's edge -- confirmed 2026-08-25 as the cause of
    # log_prior=nan in sanity_check() when these were 0.0. Values below
    # are near-zero-spin placeholders (physically "negligible spin,
    # unspecified orientation") without touching any boundary.
    "s1_theta": 1.5708, "s1_phi": 3.14159,   # midpoints of [0,pi], [0,2pi]
    "s2_theta": 1.5708, "s2_phi": 3.14159,
    "s1_mag": 0.05, "s2_mag": 0.05,           # small but strictly > 0 (bound is [0,1])
    "t_c": 0.0, "phase_c": 0.0,
    "iota": 1.5708, "psi": 0.5,
    "ra": 1.5, "dec": -0.3,
    "d_L": 1000.0,
}

# The 15 waveform parameters the pipeline needs for the reference waveform /
# sampler. mass_1_source, mass_2_source and chi_eff stay in ref_params.json
# for the record but are not sampler inputs.
PIPELINE_PARAM_KEYS = [
    "M_c", "eta",
    "s1_theta", "s1_phi", "s2_theta", "s2_phi", "s1_mag", "s2_mag",
    "d_L", "t_c", "phase_c", "iota", "psi", "ra", "dec",
]


def to_pipeline_seed(ref_params: dict, event: str = "", verbose: bool = True) -> dict:
    """Turn a ref_params dict (with None for unpublished fields, as read from
    ref_params.json) into a fully numeric dict with exactly the 15
    PIPELINE_PARAM_KEYS. None fields get the generic value from
    PIPELINE_SEED_DEFAULTS -- the ONLY place those defaults enter -- and the
    filled fields are logged, so a generic value is never mistaken for
    published data. Raises if M_c or eta is missing.
    """
    seed = {k: ref_params.get(k) for k in PIPELINE_PARAM_KEYS}
    filled = []
    for key, default in PIPELINE_SEED_DEFAULTS.items():
        if seed.get(key) is None:
            seed[key] = default
            filled.append(key)

    missing_required = [k for k in ("M_c", "eta") if seed.get(k) is None]
    if missing_required:
        raise ValueError(f"{event}: missing required field(s) with no fallback: {missing_required}")

    if filled and verbose:
        log.info("  %s: pipeline seed filled generic defaults for: %s", event, filled)

    return seed


# ------------------------------------------------------------------
# Prefetch (online, login node) / offline load (compute node)
# ------------------------------------------------------------------

def prefetch_ref_params(
    event_names: list,
    data_dir: str = DEFAULT_DATA_DIR,
    debug: bool = False,
    sleep_between_requests: float = 0.5,
    force: bool = False,
) -> dict:
    """LOGIN node only (needs internet). For each event, writes
    <data_dir>/<event>/ref_params.json (skips events that already have one,
    unless force=True). Returns {event_name: ref_param_dict} for events
    resolved now or earlier.
    """
    session = _get_session()
    resolved = {}

    for i, event in enumerate(event_names, 1):
        existing = None if force else read_event_ref_params_file(event, data_dir)
        if existing is not None:
            log.info("[%d/%d] %s: ref_params.json already exists, skipping", i, len(event_names), event)
            if existing.get("fetched_ok"):
                resolved[event] = existing["ref_params"]
            continue

        log.info("[%d/%d] %s: fetching from GWOSC...", i, len(event_names), event)
        result = build_ref_params_for_event(session, event, debug=debug)
        write_event_ref_params_file(event, data_dir, result)

        if result.fetched_ok:
            resolved[event] = result.ref_params
            log.info("  OK -- M_c=%.2f d_L=%.1f (published/derived; unpublished fields left empty) "
                      "-> %s", result.ref_params["M_c"], result.ref_params["d_L"],
                      ref_params_path(event, data_dir))
        else:
            log.error("  FAILED for %s: %s", event, result.error)

        time.sleep(sleep_between_requests)

    n_ok = len(resolved)
    n_failed = len(event_names) - n_ok
    log.info("=" * 60)
    log.info("Ref params resolved: %d / %d", n_ok, len(event_names))
    if n_failed:
        log.info("Failed events: %s", [e for e in event_names if e not in resolved])
    log.info("Each event's result -> data/<event>/%s", REF_PARAMS_FILENAME)
    log.info("=" * 60)

    return resolved


def load_ref_params_offline(
    event_names: Optional[list] = None,
    data_dir: str = DEFAULT_DATA_DIR,
) -> dict:
    """STRICT offline loader for compute/GPU nodes (no internet). Never makes
    a network call: reads only <data_dir>/<event>/ref_params.json files
    already written by prefetch_ref_params() on a login node.

    If event_names is None, uses every event folder under data_dir that has
    a metadata.json (see discover_events).

    Raises RuntimeError at once, listing the events that are missing or
    failed, so a missing event is caught in seconds, not after an hour of
    compute.
    """
    if event_names is None:
        event_names = discover_events(data_dir)
        log.info("Auto-discovered %d event(s) under %s", len(event_names), data_dir)

    resolved = {}
    missing = []
    failed = []

    for event in event_names:
        entry = read_event_ref_params_file(event, data_dir)
        if entry is None:
            missing.append(event)
            continue
        if not entry.get("fetched_ok"):
            failed.append(event)
            continue
        resolved[event] = entry["ref_params"]

    if missing or failed:
        msg_parts = []
        if missing:
            msg_parts.append(f"{len(missing)} event(s) with no ref_params.json: {missing}")
        if failed:
            msg_parts.append(f"{len(failed)} event(s) previously failed prefetch: {failed}")
        raise RuntimeError(
            "Offline ref-param load incomplete -- " + "; ".join(msg_parts) +
            f". Run `python data_prep/event_ref_params.py --prefetch --data-dir {data_dir} "
            f"--events ...` on a node with internet access for these events first."
        )

    log.info("Offline load OK: %d/%d events resolved from %s/<event>/%s",
              len(resolved), len(event_names), data_dir, REF_PARAMS_FILENAME)
    return resolved


def check_offline(event_names: list, data_dir: str = DEFAULT_DATA_DIR) -> dict:
    """Same as load_ref_params_offline but intended for a quick CLI
    sanity check before submitting a job -- see --check-offline."""
    return load_ref_params_offline(event_names, data_dir=data_dir)


def discover_events(data_dir: str = DEFAULT_DATA_DIR) -> list:
    """Return event names under data_dir that look like real events --
    i.e. have a metadata.json (written by download_gwtc.py for every
    real event, but not for incidental folders like logs/). Avoids
    accidentally passing non-event directories (e.g. 'logs') to
    --events via a plain `ls data`."""
    if not os.path.isdir(data_dir):
        return []
    events = []
    for name in sorted(os.listdir(data_dir)):
        full = os.path.join(data_dir, name)
        if os.path.isdir(full) and os.path.exists(os.path.join(full, "metadata.json")):
            events.append(name)
    return events


def main():
    parser = argparse.ArgumentParser(description="Fetch/read per-event GW reference parameters")
    parser.add_argument("--events", nargs="+", default=None,
                         help="Event names to process. Omit and use --auto-discover instead "
                              "to pick up every real event under --data-dir automatically.")
    parser.add_argument("--auto-discover", action="store_true",
                         help="Instead of --events, use every subdirectory of --data-dir "
                              "that has a metadata.json (i.e. skips non-event folders like "
                              "'logs'). Recommended for a 300-event run instead of typing "
                              "out the full event list by hand each time.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                         help="Root directory containing one folder per event "
                              "(same convention as download_gwtc.py's --outdir), "
                              "default: %(default)s")
    parser.add_argument("--debug-one", metavar="EVENT",
                         help="Dump raw GWOSC JSON for a single event and exit, "
                              "for verifying CANDIDATE_KEYS before a big run")
    parser.add_argument("--prefetch", action="store_true",
                         help="Run this on a node WITH internet access. Writes "
                              "data/<event>/ref_params.json for each event that "
                              "doesn't already have one.")
    parser.add_argument("--force", action="store_true",
                         help="With --prefetch, re-fetch even if ref_params.json already exists")
    parser.add_argument("--check-offline", action="store_true",
                         help="Verify --events all have a valid ref_params.json already "
                              "on disk, WITHOUT any network access -- run on the compute "
                              "node (or login node before submitting) to catch a missing "
                              "event before the job starts.")
    args = parser.parse_args()

    if args.debug_one:
        session = _get_session()
        result = build_ref_params_for_event(session, args.debug_one, debug=True)
        print(json.dumps(asdict(result), indent=2))
        return

    if args.auto_discover:
        events = discover_events(args.data_dir)
        print(f"Auto-discovered {len(events)} event(s) under {args.data_dir}: {events}")
    elif args.events:
        events = args.events
    else:
        print("Pass --events GW150914 GW151012 ... or --auto-discover, or use --debug-one EVENT first.")
        sys.exit(1)

    if args.check_offline:
        resolved = check_offline(events, data_dir=args.data_dir)
        print(f"OK -- all {len(resolved)} events have a valid ref_params.json.")
        return

    prefetch_ref_params(events, data_dir=args.data_dir, force=args.force)


if __name__ == "__main__":
    main()
