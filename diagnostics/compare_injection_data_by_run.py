"""
compare_injection_data_by_run.py -- compare the injection sets the selection
function uses for an O1 event (GW150914) and an O3a event (GW190503_185404):
run label, number detected, ranges of mass/redshift/distance, and whether the
weights or lnpdraw contain zeros/NaN/inf. The file mixes semi-analytic O1/O2
and real O3-O4b injections (docs/KNOWN_ISSUES.md issue 8).

Run from the repo's top folder (CPU, a few minutes):
    PYTHONPATH=pipeline python diagnostics/compare_injection_data_by_run.py
"""

from sensitivity_selector import SensitivityData
import numpy as np

SENSITIVITY_FILE = "data/injections/mixture-semi_o1_o2-real_o3_o4a_o4b-cartesian_spins_20260410130052UTC-clipped.hdf"

sd = SensitivityData(SENSITIVITY_FILE)

EVENTS_TO_CHECK = [
    ("GW150914", 1126259462.4, "O1"),
    ("GW190503_185404", 1240944862.3, "O3a"),  # GPS checked: 2019-05-03 18:54:04 UTC
]

for name, gps, expected_run in EVENTS_TO_CHECK:
    print(f"\n{'='*60}")
    print(f"{name} (expected run: {expected_run})")
    print(f"{'='*60}")
    try:
        inj = sd.for_event(gps)
    except Exception as e:
        print(f"  ERROR fetching injections: {e}")
        continue

    print(f"  run (from file):        {inj.get('run')}")
    print(f"  n_detected:              {inj.get('n_detected')}")
    print(f"  total_generated:         {inj.get('total_generated')}")
    print(f"  total_analysis_time:     {inj.get('total_analysis_time')}")

    m1 = np.asarray(inj["mass1_source"])
    m2 = np.asarray(inj["mass2_source"])
    z = np.asarray(inj["redshift"])
    dL = np.asarray(inj["luminosity_distance"])
    w = np.asarray(inj["weights"])
    lnpdraw = np.asarray(inj["lnpdraw_mass_spin_z"])

    print(f"  n injections (array len): {len(m1)}")
    print(f"  m1 range:                [{m1.min():.2f}, {m1.max():.2f}]")
    print(f"  redshift range:          [{z.min():.4f}, {z.max():.4f}]")
    print(f"  luminosity_distance range: [{dL.min():.2f}, {dL.max():.2f}]")
    print(f"  weights: min={w.min():.4e}, max={w.max():.4e}, any_zero={np.any(w==0)}, any_nan={np.any(np.isnan(w))}")
    print(f"  lnpdraw: min={lnpdraw.min():.4e}, max={lnpdraw.max():.4e}, any_nan={np.any(np.isnan(lnpdraw))}, any_inf={np.any(np.isinf(lnpdraw))}")

print(f"\n{'='*60}")
print("Compare the two blocks above. Look specifically for:")
print("  - Very different redshift/distance RANGES (would confirm O3a")
print("    reaches much farther -- expected, but check if completeness")
print("    model (schechter_completeness.npz) actually covers that range)")
print("  - Any NaN/Inf in weights or lnpdraw for O3a but not O1")
print("  - Wildly different weight magnitude scales between the two")
print(f"{'='*60}")
