"""
get_h0_summary.py -- weighted H0 summary (median + 68% interval; mean/std for
reference) of ONE saved event posterior.

Run from the repo's top folder:
    PYTHONPATH=pipeline python combine/get_h0_summary.py results_final/posteriors/GW150914_posterior.pkl
"""

import sys
import numpy as np
from posterior_utils import load_nested_samples, _get_weights

path = sys.argv[1]

ns, event = load_nested_samples(path)
h0 = np.asarray(ns["H0"])
w = _get_weights(ns)

mean = np.average(h0, weights=w)
var = np.average((h0 - mean) ** 2, weights=w)
std = np.sqrt(var)

order = np.argsort(h0)
cdf = np.cumsum(w[order])
cdf /= cdf[-1]
median = h0[order][np.searchsorted(cdf, 0.5)]
lo = h0[order][np.searchsorted(cdf, 0.16)]
hi = h0[order][np.searchsorted(cdf, 0.84)]

print(f"\n{event}")
print(f"  Standard summary: H0 = {median:.2f} (+{hi-median:.2f} / -{median-lo:.2f})")
print(f"    median: {median:.2f}")
print(f"    68% CI: [{lo:.2f}, {hi:.2f}]")
print(f"  (For reference only, not the standard convention:)")
print(f"    mean:   {mean:.2f}")
print(f"    std:    {std:.2f}")
