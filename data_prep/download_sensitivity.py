#!/usr/bin/env python3
"""
download_sensitivity.py -- data preparation step 7 (of 7): selection function.

Run from the repo's top folder on a LOGIN node (needs internet):
    python data_prep/download_sensitivity.py

Downloads from Zenodo (record 19500052, doi 10.5281/zenodo.19500052) the LVK
GWTC-5.0 cumulative search-sensitivity injections for O1+O2+O3+O4a+O4b, and
the LVK description of that file, into data/injections/, and checks both MD5
sums. Files already on disk are not downloaded again (only re-checked).

The pipeline uses only this file (pipeline/sensitivity_selector.py):
    mixture-semi_o1_o2-real_o3_o4a_o4b-cartesian_spins_20260410130052UTC-clipped.hdf
The same release also has a polar-spin version of the injections; it is not
needed. (Older versions of this script also downloaded it and wrote
run_registry.json / sensitivity_metadata.json; nothing reads those.)
"""

import hashlib
from pathlib import Path

import requests

OUTDIR = Path("data/injections")
ZENODO_RECORD = "19500052"
ZENODO_API = f"https://zenodo.org/api/records/{ZENODO_RECORD}"

# file name -> expected MD5 (from the Zenodo release)
FILES = {
    "mixture-semi_o1_o2-real_o3_o4a_o4b-cartesian_spins_20260410130052UTC-clipped.hdf":
        "867909ab2eac141905905abf63700da1",
    "gwtc-5_o1234ab_sensitivity-estimates.md":
        "5ffdec765b6b3b4935f88d88ac11a3cc",
}


def md5sum(path, chunk_size=1024 * 1024):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    """Stream url to dest (via dest.part, so a broken download never looks complete)."""
    tmp = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {100 * done / total:6.2f}% ({done / 1024**2:.1f} MB)", end="", flush=True)
    print()
    tmp.replace(dest)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    print(f"Reading Zenodo record {ZENODO_RECORD}...")
    r = requests.get(ZENODO_API, timeout=60)
    r.raise_for_status()
    urls = {f["key"]: f["links"]["self"] for f in r.json().get("files", [])}

    for name, expected in FILES.items():
        dest = OUTDIR / name
        if dest.exists():
            print(f"Already exists: {dest}")
        else:
            if name not in urls:
                raise SystemExit(f"{name} is not in Zenodo record {ZENODO_RECORD}")
            print(f"Downloading {name} ...")
            download(urls[name], dest)
        actual = md5sum(dest)
        if actual != expected:
            raise SystemExit(f"MD5 MISMATCH for {dest}: expected {expected}, got {actual}")
        print(f"  MD5: OK ({actual})")

    print("\nDone. Selection-function data is in", OUTDIR)


if __name__ == "__main__":
    main()
