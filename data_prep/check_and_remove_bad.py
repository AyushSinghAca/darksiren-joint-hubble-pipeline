#!/usr/bin/env python3
"""
check_and_remove_bad.py -- data preparation step 6 (of 7), after get_events.py.

Run from the repo's top folder, INTERACTIVELY (it asks y/N before moving
anything, so do not put it in a batch job):
    python data_prep/check_and_remove_bad.py

For every strain file data/strain/events/<event>/<detector>/*.hdf5 it checks
+/-2 s around the event's GPS time (from <event>/metadata.json). If more than
1% of those samples are NaN/Inf, the file is listed as BAD. If you answer y,
BAD files are MOVED (not deleted) to data/gw_bad_data/<event>/<detector>/,
so the pipeline no longer finds them.
"""

import h5py
import numpy as np
from pathlib import Path
import shutil

DATA_DIR = Path("data/strain/events")
BAD_DIR = Path("data/gw_bad_data")

# Check this many seconds around the catalogued event
CHECK_WINDOW = 4.0  # total window in seconds, i.e. +/-2 s around the event (older versions: 64)

# If more than this fraction of the event window is NaN/Inf,
# consider the file unusable for the event.
MAX_BAD_FRACTION = 0.01


def read_events():
    """GPS time of every event, read from data/strain/events/<event>/metadata.json
    (written by download_gwtc.py)."""

    import json

    events = {}

    for meta_path in sorted(DATA_DIR.glob("*/metadata.json")):
        event = meta_path.parent.name
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("gps") is not None:
            events[event] = float(meta["gps"])
        else:
            print(f"WARNING: {event}'s metadata.json has no gps value -- skipping")

    return events


def check_file(path, event_gps):

    with h5py.File(path, "r") as f:

        strain = f["strain/Strain"]

        gps_start = float(f["meta/GPSstart"][()])
        duration = float(f["meta/Duration"][()])

        fs = len(strain) / duration

        event_index = int(
            round((event_gps - gps_start) * fs)
        )

        half = int(
            round(CHECK_WINDOW * fs / 2)
        )

        start = max(0, event_index - half)
        stop = min(len(strain), event_index + half)

        if start >= stop:
            return False, 1.0, 0, fs

        segment = np.asarray(
            strain[start:stop]
        )

        bad = (
            ~np.isfinite(segment)
        )

        bad_fraction = np.mean(bad)

        return (
            bad_fraction <= MAX_BAD_FRACTION,
            bad_fraction,
            len(segment),
            fs
        )


def main():

    BAD_DIR.mkdir(exist_ok=True)

    events = read_events()

    files = sorted(
        DATA_DIR.glob("*/*/*.hdf5")
    )

    print("=" * 80)
    print("CHECKING GWOSC STRAIN FILES")
    print("=" * 80)

    print(f"Files found: {len(files)}")
    print()

    good = []
    bad = []

    for path in files:

        event = path.parts[-3]
        detector = path.parent.name

        if event not in events:

            print(
                f"WARNING: no event GPS for {event}"
            )

            continue

        event_gps = events[event]

        try:

            usable, bad_fraction, n, fs = check_file(
                path,
                event_gps
            )

        except Exception as e:

            print(f"ERROR: {path}")
            print(e)

            bad.append(path)
            continue

        percent = 100 * bad_fraction

        if usable:

            print(
                f"[GOOD] {event:10s} {detector} "
                f"bad={percent:.4f}%"
            )

            good.append(path)

        else:

            print(
                f"[BAD ] {event:10s} {detector} "
                f"bad={percent:.2f}%"
            )

            bad.append(path)

    print()
    print("=" * 80)
    print(f"GOOD FILES : {len(good)}")
    print(f"BAD FILES  : {len(bad)}")
    print("=" * 80)

    if bad:

        print()
        print("BAD FILES:")
        for path in bad:
            print(" ", path)

        print()
        print(
            "These files will be MOVED to:",
            BAD_DIR
        )

        answer = input(
            "\nMove bad files? [y/N]: "
        ).strip().lower()

        if answer == "y":

            for path in bad:

                event = path.parts[-3]
                detector = path.parent.name

                destination = (
                    BAD_DIR /
                    event /
                    detector
                )

                destination.mkdir(
                    parents=True,
                    exist_ok=True
                )

                shutil.move(
                    str(path),
                    str(destination / path.name)
                )

                print(
                    f"Moved: {path}"
                )

        else:

            print(
                "\nNothing was moved."
            )

    print()
    print("Finished.")


if __name__ == "__main__":
    main()
