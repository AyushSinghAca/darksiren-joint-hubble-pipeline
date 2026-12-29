"""
run_ns.py -- runs ONE event end to end. Called by slurm/submit_pipeline.sh
(normally via slurm/submit_parallel_events.sh); run from the repo's top folder.

Settings (environment variables, set with sbatch --export=ALL,...):
    EVENT_NAME   default GW150914
    OUTPUT_DIR   default "."            (submit scripts use results_final)
    N_LIVE       default 500            live points
    CHUNK_SIZE   default 400000         galaxies per chunk in the galaxy term
                                        (memory only; the result does not depend on it)

Steps: skip the event if its posterior already exists -> run
pipeline/joint_pipeline_full.py (builds the joint likelihood) -> nested
sampling -> save ONE file per event:
    OUTPUT_DIR/posteriors/<event>_posterior.pkl   all samples + loglikelihood + loglikelihood_birth
                                                  (weights rebuilt by anesthetic; read by combine/)
Run time, n_live and chunk size are printed in the job log (logs/pipeline_<jobid>.out).
(Until Dec 2026 it also wrote ns_results_*.pkl and an unweighted ns_samples_*.csv with the same
samples; nothing read them, so they were removed.)
"""

import os

N_LIVE = int(os.environ.get("N_LIVE", 500))
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 400_000))
EVENT_NAME = os.environ.get("EVENT_NAME", "GW150914")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", ".")
os.makedirs(OUTPUT_DIR, exist_ok=True)

_existing_posterior = os.path.join(OUTPUT_DIR, "posteriors", f"{EVENT_NAME}_posterior.pkl")
if os.path.exists(_existing_posterior):
    print(f"SKIPPING {EVENT_NAME}: posterior already exists at {_existing_posterior}")
    import sys
    sys.exit(0)

exec(open("pipeline/joint_pipeline_full.py").read())

# ============================================================
# Run the actual sampling and save results
# ============================================================
import time

print(f"\n{'='*60}")
print(f"STARTING NESTED SAMPLING RUN (n_live={N_LIVE}, chunk_size={CHUNK_SIZE})")
print(f"{'='*60}\n")

t0 = time.time()
samples, state = run_nested_sampling(n_live=N_LIVE)
elapsed = time.time() - t0
print(f"\nTotal wall time: {elapsed:.1f}s ({elapsed/60:.1f} min)")

physical = samples_to_physical(samples)

print(f"\nH0 posterior summary:")
print(f"  median: {np.median(physical['H0']):.2f}")
print(f"  16-84 pct: [{np.percentile(physical['H0'], 16):.2f}, {np.percentile(physical['H0'], 84):.2f}]")
print(f"  min/max: [{physical['H0'].min():.2f}, {physical['H0'].max():.2f}]")


# ============================================================
# Save the posterior used by combine/ (weights rebuilt from logL / logL_birth).
# ============================================================
print(f"\nH0 posterior summary above is UNWEIGHTED (quick eyeballing only --")
print(f"nested-sampling dead points are not equally weighted).")

from posterior_utils import save_posterior
save_posterior(samples, physical, EVENT_NAME, outdir=os.path.join(OUTPUT_DIR, "posteriors"))

try:
    nss_df = build_nested_samples_dataframe(samples, physical)
    w = nss_df.get_weights()
    h0 = np.asarray(nss_df["H0"])
    print(f"\nH0 posterior summary (WEIGHTED, from anesthetic.NestedSamples):")
    print(f"  weighted mean: {np.average(h0, weights=w):.2f}")
except Exception as e:
    print(f"\nWARNING: could not compute weighted H0 summary ({e}) -- "
          f"run posterior_utils.verify_weights_api() to check the weights API name.")
