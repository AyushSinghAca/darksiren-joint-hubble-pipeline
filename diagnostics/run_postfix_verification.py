"""
run_postfix_verification.py -- quick end-to-end check for one event:
sanity_check(), then a short nested-sampling run (n_live=100), then the H0
summary (unweighted and properly weighted). Written to verify the fR fix
(Aug 2026); useful after any change to the likelihood.

Run from the repo's top folder (GPU, roughly 30-60 min):
    EVENT_NAME=GW150914 PYTHONPATH=pipeline:data_prep python diagnostics/run_postfix_verification.py
"""

exec(open("pipeline/joint_pipeline_full.py").read())

print("\n" + "=" * 60)
print("POST-FIX VERIFICATION: sanity_check() + short sampling run")
print("=" * 60)

sanity_check()

import time
t0 = time.time()
samples, state = run_nested_sampling(n_live=100)
elapsed = time.time() - t0
print(f"\nDone in {elapsed:.1f}s ({elapsed/60:.1f} min)")

physical = samples_to_physical(samples)
import numpy as np
h0 = physical["H0"]

print("\n" + "=" * 60)
print("RESULT (unweighted, quick check only)")
print("=" * 60)
print(f"H0 median: {np.median(h0):.2f}")
print(f"H0 mean:   {np.mean(h0):.2f}")
print(f"H0 min/max: {h0.min():.2f} / {h0.max():.2f}")

nss_df = build_nested_samples_dataframe(samples, physical)
w = nss_df.get_weights()
h0_w = np.asarray(nss_df["H0"])
order = np.argsort(h0_w)
cdf = np.cumsum(w[order]); cdf /= cdf[-1]
median_w = h0_w[order][np.searchsorted(cdf, 0.5)]
lo_w = h0_w[order][np.searchsorted(cdf, 0.16)]
hi_w = h0_w[order][np.searchsorted(cdf, 0.84)]

print("\nRESULT (properly WEIGHTED)")
print(f"H0 = {median_w:.2f} (+{hi_w-median_w:.2f} / -{median_w-lo_w:.2f})")
print(f"68%% interval: [{lo_w:.2f}, {hi_w:.2f}]")
print("=" * 60)
