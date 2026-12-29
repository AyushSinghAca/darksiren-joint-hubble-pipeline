#!/usr/bin/env python3
"""Select the correct detection criterion (SNR vs FAR) and pull the
matching injection subset from the combined sensitivity file, based on
which real event/GPS time is being analyzed.

O1/O2 have no dedicated search pipelines in this file's `searches` list --
selection for those runs uses the single semianalytic network SNR column.
O3/O4 use the minimum real-search FAR, but only across the FAR columns
belonging to that specific run's search family (o3_*, o4a_*, or o4b_*) --
mixing FAR columns across runs would give a meaningless combined value.

This file is loaded once and cached -- masks are computed once per
observing run (not once per event), since many real events share the same
run.
"""

import numpy as np
import h5py

try:
    from gwosc.datasets import event_gps
except ImportError:
    event_gps = None


SENSITIVITY_FILE = (
    "data/injections/"
    "mixture-semi_o1_o2-real_o3_o4a_o4b-cartesian_spins_"
    "20260410130052UTC-clipped.hdf"
)

# GPS start/end for each observing run.
RUN_BOUNDARIES = {
    "O1": (1126051217, 1164556817),
    "O2": (1164556817, 1187733618),
    "O3a": (1238166018, 1253977218),
    "O3b": (1256655618, 1269363618),
    "O4a": (1368975618, 1389456018),
    "O4b": (1396969218, 1422118818),
}

SNR_RUNS = {"O1", "O2"}
FAR_RUNS = {"O3a", "O3b", "O4a", "O4b"}

# Maps a run to the search-column prefix that owns its FAR/p_astro/
# ranking_statistic fields in this file. Note O3a and O3b share the same
# "o3_" search family (there's no separate o3a_/o3b_ split in `searches`).
RUN_SEARCH_PREFIX = {
    "O3a": "o3_",
    "O3b": "o3_",
    "O4a": "o4a_",
    "O4b": "o4b_",
}


def identify_run(gps_time):
    """Return the observing run label containing this GPS time."""
    for run, (start, end) in RUN_BOUNDARIES.items():
        if start <= gps_time <= end:
            return run
    raise ValueError(
        f"GPS time {gps_time} does not fall inside a configured observing run."
    )


def resolve_event_gps(event):
    """Accept either a numeric GPS time or a GWOSC event name string."""
    if isinstance(event, (int, float)):
        return float(event)
    if isinstance(event, str):
        if event_gps is None:
            raise ImportError(
                "gwosc is required to resolve an event name to a GPS time "
                "(pip install gwosc, or pass a numeric GPS time instead)."
            )
        return float(event_gps(event))
    raise TypeError(
        f"event must be a GPS time (float) or event name (str), got {type(event)}"
    )


class SensitivityData:
    """Loads the combined sensitivity/injection file once, and serves
    per-run detection masks + weighted quantities on demand.

    Use one instance across your whole run (not one per event) -- the
    underlying HDF5 arrays and per-run masks are cached in memory after
    the first load/computation.
    """

    def __init__(
        self,
        filename=SENSITIVITY_FILE,
        snr_threshold=10.0,
        far_threshold=1.0,
    ):
        self.filename = filename
        self.snr_threshold = snr_threshold
        self.far_threshold = far_threshold
        self._data = None
        self.num_accepted = None
        self.total_generated = None
        self.total_analysis_time = None
        self.searches = None
        self._mask_cache = {}
        self._load()

    def _load(self):
        with h5py.File(self.filename, "r") as f:
            self.num_accepted = int(f.attrs["num_accepted"])
            self.total_generated = float(f.attrs["total_generated"])
            self.total_analysis_time = float(f.attrs["total_analysis_time"])
            self.searches = [
                s.decode() if isinstance(s, bytes) else str(s)
                for s in f.attrs["searches"]
            ]

            events = f["events"]
            self._data = {
                "mass1_source": events["mass1_source"][:],
                "mass2_source": events["mass2_source"][:],
                "redshift": events["redshift"][:],
                "luminosity_distance": events["luminosity_distance"][:],
                "dluminosity_distance_dredshift": events[
                    "dluminosity_distance_dredshift"
                ][:],
                "spin1x": events["spin1x"][:],
                "spin1y": events["spin1y"][:],
                "spin1z": events["spin1z"][:],
                "spin2x": events["spin2x"][:],
                "spin2y": events["spin2y"][:],
                "spin2z": events["spin2z"][:],
                "inclination": events["inclination"][:],
                "time_geocenter": events["time_geocenter"][:],
                "snr": events["semianalytic_observed_phase_maximized_snr_net"][:],
                "weights": events["weights"][:],
                "lnpdraw_mass_spin_z": events[
                    "lnpdraw_mass1_source_mass2_source_redshift_"
                    "spin1x_spin1y_spin1z_spin2x_spin2y_spin2z"
                ][:],
                "lnpdraw_inclination": events["lnpdraw_inclination"][:],
            }

            # Keep the raw FAR columns around (not pre-combined) so
            # mask_for_run can select the right run-specific subset later.
            self._far_columns = {
                name: events[name][:]
                for name in events.dtype.names
                if name.endswith("_far")
            }

    def mask_for_run(self, run):
        """Boolean detection mask for a given run -- computed once, then
        cached for subsequent events in the same run."""
        if run in self._mask_cache:
            return self._mask_cache[run]

        start, end = RUN_BOUNDARIES[run]
        time_mask = (self._data["time_geocenter"] >= start) & (
            self._data["time_geocenter"] <= end
        )

        if run in SNR_RUNS:
            detection_mask = self._data["snr"] > self.snr_threshold
        elif run in FAR_RUNS:
            prefix = RUN_SEARCH_PREFIX[run]
            run_far_arrays = [
                arr
                for name, arr in self._far_columns.items()
                if name.startswith(prefix)
            ]
            if not run_far_arrays:
                raise ValueError(
                    f"No FAR columns found for run {run} with prefix "
                    f"'{prefix}' -- check RUN_SEARCH_PREFIX against the "
                    "actual searches attribute."
                )
            far = np.min(run_far_arrays, axis=0)
            detection_mask = far < self.far_threshold
        else:
            raise ValueError(f"Unknown observing run: {run}")

        mask = time_mask & detection_mask
        self._mask_cache[run] = mask
        return mask

    def for_event(self, event):
        """Given a real event (GPS time or GWOSC event name e.g.
        'GW150914'), pick the run-appropriate detection criterion and
        return the matching injection subset + bookkeeping needed for a
        p_det / N_exp calculation."""
        gps = resolve_event_gps(event)
        run = identify_run(gps)
        criterion = "SNR" if run in SNR_RUNS else "FAR"
        mask = self.mask_for_run(run)

        return {
            "event": event,
            "gps": gps,
            "run": run,
            "criterion": criterion,
            "mask": mask,
            "n_detected": int(mask.sum()),
            "num_accepted": self.num_accepted,
            "total_generated": self.total_generated,
            "total_analysis_time": self.total_analysis_time,
            # pre-masked arrays, ready to feed into the p_det sum
            "weights": self._data["weights"][mask],
            "lnpdraw_mass_spin_z": self._data["lnpdraw_mass_spin_z"][mask],
            "lnpdraw_inclination": self._data["lnpdraw_inclination"][mask],
            "mass1_source": self._data["mass1_source"][mask],
            "mass2_source": self._data["mass2_source"][mask],
            "redshift": self._data["redshift"][mask],
            "luminosity_distance": self._data["luminosity_distance"][mask],
            "inclination": self._data["inclination"][mask],
            "spin1x": self._data["spin1x"][mask],
            "spin1y": self._data["spin1y"][mask],
            "spin1z": self._data["spin1z"][mask],
            "spin2x": self._data["spin2x"][mask],
            "spin2y": self._data["spin2y"][mask],
            "spin2z": self._data["spin2z"][mask],
        }


if __name__ == "__main__":
    # Quick sanity check before trusting this against real events.
    with h5py.File(SENSITIVITY_FILE, "r") as f:
        print("Top-level attrs:", list(f.attrs.keys()))
        print("Searches:", list(f.attrs["searches"]))
        print("Event fields:", list(f["events"].dtype.names))

    sens = SensitivityData()

    for event in ["GW150914", "GW170817"]:
        result = sens.for_event(event)
        print(
            f"{event}: run={result['run']}, criterion={result['criterion']}, "
            f"n_detected={result['n_detected']}"
        )
