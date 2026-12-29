"""
clean_glade.py -- make data/glade/glade_plus_clean.h5 (the galaxy catalogue the
pipeline reads) from the raw download data/glade/GLADE+.txt.

For a fresh setup only. Run from the repo's top folder, after download_glade.py:
    python data_prep/clean_glade.py

Keeps galaxies with RA, Dec, z_helio > 0 and z_err > 0; saves RA, Dec, z_helio,
z_err, dist_flag under key "galaxies". Stops if the output file already exists.
Note: written in Dec 2026 to replace the original (lost) August cleaning code;
not yet checked against the existing file row by row.
"""
import ast, os, sys
import numpy as np
import pandas as pd

RAW = "data/glade/GLADE+.txt"
OUT = "data/glade/glade_plus_clean.h5"
KEEP = ["RA", "Dec", "z_helio", "z_err", "dist_flag"]

if os.path.exists(OUT):
    sys.exit(f"{OUT} already exists -- nothing to do.")

# use the same GLADE+ column names as build_completeness_data.py
tree = ast.parse(open("data_prep/build_completeness_data.py").read())
cols = next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
            and any(getattr(t, "id", "") == "GLADE_COLUMNS" for t in n.targets))
lower = [c.lower() for c in cols]
idx = {k: lower.index(k.lower()) for k in KEEP}          # fails loudly if a name differs

parts = []
for chunk in pd.read_csv(RAW, sep=r"\s+", header=None, names=cols, usecols=sorted(idx.values()),
                         na_values=["null"], chunksize=2_000_000):
    chunk = chunk.rename(columns={cols[i]: k for k, i in idx.items()})[KEEP].apply(pd.to_numeric, errors="coerce")
    ok = (np.isfinite(chunk.RA) & np.isfinite(chunk.Dec)
          & (chunk.z_helio > 0) & (chunk.z_err > 0))
    parts.append(chunk[ok])
    print(f"  {sum(len(p) for p in parts):,} galaxies kept so far", flush=True)

gal = pd.concat(parts, ignore_index=True)
gal.to_hdf(OUT, key="galaxies", mode="w")
print(f"saved {OUT}: {len(gal):,} galaxies")
