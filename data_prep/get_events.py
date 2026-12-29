"""
get_events.py -- data preparation step 5 (of 7): THE command to get GW events.

Run from the repo's top folder on a LOGIN node (needs internet):
    python data_prep/get_events.py --n-events 30                 # first 30 events in time order
    python data_prep/get_events.py --events GW190425 GW190412    # named events
    python data_prep/get_events.py --n-events 30 --build-only    # metadata only, no strain

It runs, in order, and stops at the first failure:
  1. download_gwtc.py                                  strain + metadata.json
                                                       -> data/strain/events/<event>/
  2. event_ref_params.py --prefetch --auto-discover    -> <event>/ref_params.json
  3. event_ref_params.py --check-offline               (skip with --skip-check)
Re-running is safe: whatever is already on disk is skipped.
Next: check_and_remove_bad.py (step 6).
Only O1-O3 events are available this way (GWTC-1 / 2.1 / 3); the current data
has 30 events.
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def run(cmd: list, description: str):
    print(f"\n{'=' * 60}")
    print(description)
    print("=" * 60)
    print("  $ " + " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\nFAILED: {description} (exit code {result.returncode})")
        print("Stopping here -- not running the next step on an incomplete result.")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(
        description="Download GW events and prefetch their reference parameters in one step"
    )
    parser.add_argument("--n-events", type=int, default=None,
                         help="Number of first chronological events to download (passed to download_gwtc.py)")
    parser.add_argument("--events", nargs="+", default=None,
                         help="Explicit event names to download instead of chronological discovery")
    parser.add_argument("--detectors", nargs="+", default=["H1", "L1", "V1"],
                         choices=["H1", "L1", "V1"],
                         help="Detectors to download (passed to download_gwtc.py)")
    parser.add_argument("--outdir", default="data/strain/events",
                         help="Directory to download events into / read ref params from -- "
                              "same convention both underlying scripts already use, default: %(default)s")
    parser.add_argument("--build-only", action="store_true",
                         help="Passed to download_gwtc.py -- metadata only, no strain files. "
                              "Ref params are still prefetched either way.")
    parser.add_argument("--skip-check", action="store_true",
                         help="Skip the final --check-offline verification step")
    args = parser.parse_args()

    if not args.n_events and not args.events:
        print("Pass --n-events N or --events EVENT1 EVENT2 ...")
        sys.exit(1)

    # --- Step 1: download strain + metadata.json for new events ---
    download_cmd = ["python", "data_prep/download_gwtc.py", "--outdir", args.outdir,
                     "--detectors", *args.detectors]
    if args.events:
        download_cmd += ["--events", *args.events]
    else:
        download_cmd += ["--n-events", str(args.n_events)]
    if args.build_only:
        download_cmd += ["--build-only"]

    run(download_cmd, "Step 1/2: Downloading GWOSC strain data + metadata.json")

    # --- Step 2: prefetch ref_params.json for everything now on disk ---
    # --auto-discover means this naturally covers events downloaded in
    # THIS run plus any from earlier runs that hadn't been prefetched
    # yet -- already-fetched events are skipped (no --force), so this
    # is safe and fast to re-run.
    prefetch_cmd = ["python", "data_prep/event_ref_params.py", "--prefetch",
                     "--data-dir", args.outdir, "--auto-discover"]

    run(prefetch_cmd, "Step 2/2: Prefetching published reference parameters (GWOSC)")

    # --- Final check ---
    if not args.skip_check:
        check_cmd = ["python", "data_prep/event_ref_params.py", "--check-offline",
                      "--data-dir", args.outdir, "--auto-discover"]
        run(check_cmd, "Final check: verifying every event has a valid ref_params.json")

    print("\nDone. Every event under "
          f"'{args.outdir}' now has both metadata.json and ref_params.json "
          "(where GWOSC had data to fetch).")


if __name__ == "__main__":
    main()
