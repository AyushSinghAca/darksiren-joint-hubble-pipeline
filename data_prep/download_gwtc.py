"""
download_gwtc.py -- download GWOSC strain data + metadata, one folder per event.

Normally run for you by get_events.py (data preparation step 5). On its own,
from the repo's top folder on a LOGIN node:
    python data_prep/download_gwtc.py --n-events 30
    python data_prep/download_gwtc.py --events GW150914 GW170814

Writes, for each event, data/strain/events/<event>/:
    metadata.json   GPS time, catalog/version used, detectors with strain,
                    strain_status and strain_attempts (why nothing was found)
    H1/ L1/ V1/     4096 s, 16 kHz HDF5 strain files
plus a log in data/strain/events/logs/download.log.
Events come in time order from GWTC-1, GWTC-2.1 and GWTC-3 (confident), so
O1-O3 only. Files already on disk are skipped, so re-running is safe.
If the preferred catalog version of an event has no strain files, its other
versions are tried (find_strain_files).
"""
import argparse
import json
import logging
import os
import re
import sys
import time

import requests
import socket

# ------------------------------------------------------------------
# DNS workaround for gwosc.org (Aug 2026): gwosc.org's DNS sometimes failed
# (SERVFAIL, also via public resolvers) while the server itself was fine, so
# lookups of gwosc.org / www.gwosc.org are sent straight to GWOSC_IP.
# TLS certificate checks still use the host name, so this is safe.
# Turn off with GWOSC_DNS_OVERRIDE=0; if the address changes, find the new
# one with `nslookup gwosc.org 8.8.8.8` and set GWOSC_IP=<new ip>.

GWOSC_DNS_OVERRIDE_ENABLED = os.environ.get("GWOSC_DNS_OVERRIDE", "1") == "1"
GWOSC_KNOWN_IP = os.environ.get("GWOSC_IP", "131.215.5.239")
_GWOSC_HOSTNAMES = {"gwosc.org", "www.gwosc.org"}
_original_getaddrinfo = socket.getaddrinfo


def _gwosc_patched_getaddrinfo(host, *args, **kwargs):
    if GWOSC_DNS_OVERRIDE_ENABLED and host in _GWOSC_HOSTNAMES:
        host = GWOSC_KNOWN_IP
    return _original_getaddrinfo(host, *args, **kwargs)


socket.getaddrinfo = _gwosc_patched_getaddrinfo

try:
    from gwosc.datasets import find_datasets, event_gps
except ImportError:
    find_datasets = None
    event_gps = None


BASE_URL = "https://gwosc.org/api/v2"
METADATA_SCHEMA_VERSION = 2  # bump this if metadata.json's structure changes

CATALOGS = ["GWTC-1-confident", "GWTC-2.1-confident", "GWTC-3-confident"]

# Retry these transient failures (network errors, 429, 5xx) -- we hit them on Tursa.
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2.0  # seconds, doubles each retry


def get_session():
    s = requests.Session()
    s.headers.update({"User-Agent": "GWOSC-downloader/1.0"})
    return s


def _get_with_retry(session, url, **kwargs):
    """GET with exponential-backoff retry on transient network/HTTP errors.
    Does NOT retry on 4xx errors other than 429 (those are real problems,
    not transient ones) -- only network exceptions, 429, and 5xx."""
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = session.get(url, **kwargs)
            if r.status_code in RETRYABLE_STATUS_CODES:
                raise requests.exceptions.HTTPError(
                    f"Retryable status {r.status_code}", response=r
                )
            r.raise_for_status()
            return r
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.HTTPError) as e:
            last_exc = e
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF_BASE * (2 ** (attempt - 1))
                logging.warning("  Request failed (attempt %d/%d): %s -- retrying in %.1fs",
                                 attempt, MAX_RETRIES, e, wait)
                time.sleep(wait)
    raise last_exc


def get_chronological_events():
    """Return every confident event across the known catalogs, sorted by
    GPS time (earliest first). Requires the gwosc package."""
    if find_datasets is None:
        raise ImportError(
            "gwosc package is required for dynamic event discovery "
            "(pip install gwosc), or pass --events explicitly to skip "
            "discovery."
        )

    version_suffix = re.compile(r"-v\d+$")

    raw_names = set()
    for cat in CATALOGS:
        try:
            raw_names.update(find_datasets(type="events", catalog=cat))
        except Exception as e:
            logging.warning("Could not list catalog %s: %s", cat, e)

    base_to_gps = {}
    for raw_name in raw_names:
        base_name = version_suffix.sub("", raw_name)
        if base_name in base_to_gps:
            continue
        try:
            base_to_gps[base_name] = event_gps(raw_name)
        except Exception as e:
            logging.warning("Could not get GPS time for %s: %s", raw_name, e)

    events_with_gps = sorted(base_to_gps.items(), key=lambda pair: pair[1])
    return [name for name, _ in events_with_gps]


def get_event(session, event):
    """Get the main GWOSC event information (versions list, etc.)."""
    url = f"{BASE_URL}/events/{event}"
    r = _get_with_retry(session, url, timeout=60)
    return r.json()


def select_metadata_version(event_data, event):
    """Pick which version to use for basic event metadata (GPS reference,
    catalog label) -- prefer GWTC-1-confident, else the latest available.
    This is ONLY for metadata purposes -- strain lookup is handled
    separately below and does NOT assume this same version has strain
    (that assumption was the actual bug: some catalog releases, e.g.
    IAS-O3a, carry parameter-estimation metadata but no strain files,
    while another release of the SAME event, e.g. GWTC-2.1-confident,
    does)."""
    versions = event_data.get("versions", [])
    if not versions:
        raise RuntimeError(f"No versions found for {event}")

    for v in versions:
        if v.get("catalog") == "GWTC-1-confident":
            return v

    return versions[-1]


def get_strain_files_for_version(session, event, version, requested_detectors):
    """Strain files for ONE specific version, filtered to requested
    detectors. Returns [] (not an error) if this particular version
    simply has no strain files -- that's an expected, normal outcome
    for some catalog releases, not a failure."""
    version_number = version["version"]
    url = f"{BASE_URL}/event-versions/{event}-v{version_number}/strain-files"
    params = {"sample-rate": 16, "duration": 4096, "file-format": "hdf5"}
    r = _get_with_retry(session, url, params=params, timeout=60)
    results = r.json().get("results", [])
    return [x for x in results if x.get("detector") in requested_detectors]


def find_strain_files(session, event, event_data, preferred_version, requested_detectors):
    """THE CORE FIX: try the preferred (metadata) version first, but if it
    returns zero strain files, automatically try every OTHER version
    listed for this event -- discovered from the API, not hardcoded per
    event -- until one succeeds or all are exhausted.

    Returns (files, version_that_supplied_them_or_None, attempts_log).
    """
    versions = event_data.get("versions", [])
    preferred_key = (preferred_version.get("catalog"), preferred_version.get("version"))
    ordered = [preferred_version] + [
        v for v in versions
        if (v.get("catalog"), v.get("version")) != preferred_key
    ]

    attempts = []
    for v in ordered:
        catalog, version_number = v.get("catalog"), v.get("version")
        try:
            files = get_strain_files_for_version(session, event, v, requested_detectors)
        except Exception as e:
            attempts.append({"catalog": catalog, "version": version_number, "result": f"ERROR: {e}"})
            continue

        attempts.append({"catalog": catalog, "version": version_number, "result": len(files)})
        if files:
            if v is not preferred_version:
                logging.info("  Metadata version (%s v%s) had no strain -- "
                             "found strain in %s v%s instead",
                             preferred_version.get("catalog"), preferred_version.get("version"),
                             catalog, version_number)
            return files, v, attempts

    return [], None, attempts


def build_metadata(event, event_data, metadata_version, strain_version, strain_status, strain_attempts):
    """Records metadata version and strain version SEPARATELY (they can
    genuinely differ -- see find_strain_files docstring), plus an
    explicit strain_status/strain_attempts trail so a zero-strain event
    is self-diagnosing rather than silently looking like a normal
    (empty) result."""
    metadata = {
        "metadata_schema_version": METADATA_SCHEMA_VERSION,
        "event": event,
        "catalog": metadata_version.get("catalog", ""),
        "version": metadata_version.get("version", ""),
        "strain_status": strain_status,  # "available" | "unavailable"
        "strain_attempts": strain_attempts,
    }
    if strain_version is not None:
        metadata["strain_catalog"] = strain_version.get("catalog", "")
        metadata["strain_version"] = strain_version.get("version", "")
    else:
        metadata["strain_catalog"] = None
        metadata["strain_version"] = None
    return metadata


def download_file(session, url, destination):
    os.makedirs(os.path.dirname(destination), exist_ok=True)

    if os.path.exists(destination) and os.path.getsize(destination) == 0:
        logging.info("Removing zero-byte file: %s", destination)
        os.remove(destination)

    if os.path.exists(destination) and os.path.getsize(destination) > 0:
        logging.info("Already exists: %s", destination)
        return True

    tmp = destination + ".part"
    logging.info("Downloading:")
    logging.info("  %s", url)
    logging.info("  -> %s", destination)

    try:
        with session.get(url, stream=True, timeout=(30, 300)) as r:
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            last_report = time.time()

            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if now - last_report > 5:
                        if total:
                            pct = 100.0 * done / total
                            logging.info(
                                "  %.1f%% (%d / %d MB)",
                                pct, done // 1024**2, total // 1024**2,
                            )
                        else:
                            logging.info("  %d MB", done // 1024**2)
                        last_report = now

        if os.path.getsize(tmp) == 0:
            raise RuntimeError("Downloaded file is zero bytes")

        os.replace(tmp, destination)
        logging.info("  DONE: %.2f GB", os.path.getsize(destination) / 1024**3)
        return True

    except Exception as e:
        logging.error("  FAILED: %s", e)
        if os.path.exists(tmp):
            os.remove(tmp)
        return False


def process_event(session, event, event_dir, detectors, build_only):
    """Download everything for one event into event_dir/, and write a
    single metadata.json inside that same folder.

    Returns (n_files, successful, failed, available_detectors_set).
    """
    os.makedirs(event_dir, exist_ok=True)

    # One get_event() call, used for both the metadata version and the
    # strain-version search.
    event_data = get_event(session, event)
    metadata_version = select_metadata_version(event_data, event)
    logging.info("  metadata version: catalog=%s version=%s",
                  metadata_version.get("catalog"), metadata_version.get("version"))

    files, strain_version, strain_attempts = find_strain_files(
        session, event, event_data, metadata_version, detectors
    )

    strain_status = "available" if files else "unavailable"
    metadata = build_metadata(event, event_data, metadata_version, strain_version,
                               strain_status, strain_attempts)

    if event_gps is not None:
        try:
            metadata["gps"] = float(event_gps(event))
            logging.info("  merger GPS=%s", metadata["gps"])
        except Exception as e:
            logging.warning("  Could not resolve merger GPS for %s: %s", event, e)
            metadata["gps"] = None
    else:
        logging.warning("  gwosc not available -- merger GPS not cached")
        metadata["gps"] = None

    if not files:
        logging.warning("  WARNING: No strain files found for %s after trying %d version(s):",
                         event, len(strain_attempts))
        for a in strain_attempts:
            logging.warning("    catalog=%s version=%s -> %s",
                             a["catalog"], a["version"], a["result"])
    else:
        logging.info("  strain files found: %d (from %s v%s)",
                      len(files), strain_version.get("catalog"), strain_version.get("version"))

    available_detectors = {x.get("detector") for x in files}
    missing_detectors = set(detectors) - available_detectors
    metadata["requested_detectors"] = sorted(detectors)
    metadata["available_detectors"] = sorted(available_detectors)
    metadata["missing_detectors"] = sorted(missing_detectors)
    if missing_detectors:
        logging.info("  missing detectors (not necessarily an error -- e.g. pre-2017 "
                      "events genuinely have no V1): %s", sorted(missing_detectors))

    strain_records = []
    successful = 0
    failed = 0

    merger_gps = metadata.get("gps")

    for x in files:
        detector = x.get("detector")
        gps_start = x.get("gps_start")
        duration = x.get("duration")
        url = x.get("download_url") or x.get("hdf5_url") or x.get("gwf_url")

        if not url:
            logging.warning("  No HDF5 URL for %s", detector)
            continue

        # GPS timing sanity check -- the merger must actually fall
        # inside the downloaded segment, or something's wrong upstream.
        if merger_gps is not None and gps_start is not None and duration:
            if not (gps_start <= merger_gps <= gps_start + duration):
                logging.warning(
                    "  WARNING: merger GPS %.1f falls OUTSIDE the strain segment "
                    "[%.1f, %.1f] for %s -- this file may not actually cover the event",
                    merger_gps, gps_start, gps_start + duration, detector,
                )

        filename = os.path.basename(url.split("?")[0])
        destination = os.path.join(event_dir, detector, filename)

        record = {
            "detector": detector,
            "gps_start": gps_start,
            "sample_rate_kHz": x.get("sample_rate_kHz", ""),
            "duration": duration,
            "file_format": x.get("file_format") or x.get("format") or "hdf5",
            "url": url,
            "local_path": os.path.relpath(destination, event_dir),
        }

        if not build_only:
            ok = download_file(session, url, destination)
            record["downloaded"] = ok
            if ok:
                successful += 1
            else:
                failed += 1
        else:
            record["downloaded"] = None

        strain_records.append(record)

    metadata["strain_files"] = strain_records

    metadata_path = os.path.join(event_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logging.info("  metadata -> %s", metadata_path)

    return len(strain_records), successful, failed, available_detectors


def main():
    parser = argparse.ArgumentParser(
        description="Download GWOSC strain data + metadata, one folder per event"
    )
    parser.add_argument("--n-events", type=int, default=5)
    parser.add_argument("--events", nargs="+", default=None)
    parser.add_argument("--detectors", nargs="+", default=["H1", "L1", "V1"],
                         choices=["H1", "L1", "V1"])
    parser.add_argument("--outdir", default="data/strain/events")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()

    if args.n_events < 1:
        print("ERROR: --n-events must be >= 1")
        sys.exit(1)

    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)
    logdir = os.path.join(outdir, "logs")
    os.makedirs(logdir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(logdir, "download.log")),
        ],
    )

    logging.info("=" * 60)
    logging.info("GWOSC downloader")
    logging.info("=" * 60)

    if args.events:
        all_events = args.events
        logging.info("Using explicit event list (%d events)", len(all_events))
    else:
        logging.info("Discovering chronological event list...")
        all_events = get_chronological_events()
        logging.info("Found %d confident events across catalogs", len(all_events))

    if args.n_events > len(all_events):
        logging.warning(
            "Requested %d events but only %d are available -- using all of them.",
            args.n_events, len(all_events),
        )
    selected_events = all_events[: args.n_events]

    logging.info("Events requested: %d", len(selected_events))
    logging.info("Detectors: %s", ",".join(args.detectors))

    session = get_session()

    total_files = 0
    successful = 0
    failed = 0
    events_with_strain = 0
    events_without_strain = 0
    detector_counts = {d: 0 for d in args.detectors}

    for i, event in enumerate(selected_events, 1):
        logging.info("[%d/%d] %s", i, len(selected_events), event)
        event_dir = os.path.join(outdir, event)
        try:
            n_files, ok, bad, available_detectors = process_event(
                session, event, event_dir, args.detectors, args.build_only
            )
            total_files += n_files
            successful += ok
            failed += bad
            if n_files > 0:
                events_with_strain += 1
            else:
                events_without_strain += 1
            for d in available_detectors:
                if d in detector_counts:
                    detector_counts[d] += 1
        except Exception as e:
            logging.error("  ERROR processing %s: %s", event, e)
            events_without_strain += 1

    logging.info("=" * 60)
    logging.info("SUMMARY")
    logging.info("=" * 60)
    logging.info("Events processed:       %d", len(selected_events))
    logging.info("Events with strain:     %d", events_with_strain)
    logging.info("Events WITHOUT strain:  %d", events_without_strain)
    for d, count in detector_counts.items():
        logging.info("%s files (events):       %d", d, count)
    logging.info("Strain files selected:  %d", total_files)
    if args.build_only:
        logging.info("BUILD-ONLY: no files downloaded.")
    else:
        logging.info("Successful downloads:   %d", successful)
        logging.info("Failed downloads:       %d", failed)
    if events_without_strain:
        logging.warning("%d event(s) have NO strain data -- check their metadata.json's "
                         "strain_attempts field for why.", events_without_strain)
    logging.info("=" * 60)


if __name__ == "__main__":
    main()
