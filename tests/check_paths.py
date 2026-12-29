#!/usr/bin/env python3
"""
check_repo_paths.py -- after repoint_paths.py --apply, check that every file path
the repo's scripts name really exists under the new layout, and that nothing
still points to the old names or to gw_data.

    cd ~/hubble/darksiren/joint_h0_pipeline
    python ~/check_repo_paths.py

Read-only. Prints OK / MISSING / OLD-NAME lines and a final verdict.
"""
import glob
import os
import py_compile
import re
import sys

if not os.path.isdir("pipeline"):
    sys.exit("Run this from the top folder of joint_h0_pipeline.")

files = sorted(glob.glob("*/*.py") + glob.glob("*/*.sh"))
files = [f for f in files if not f.startswith(("data/", "tests/"))]
bad = 0

# 1. everything compiles
for f in files:
    if f.endswith(".py"):
        try:
            py_compile.compile(f, doraise=True)
        except py_compile.PyCompileError as e:
            print(f"COMPILE-ERROR  {f}: {e}"); bad += 1
print(f"[1] compiled {sum(f.endswith('.py') for f in files)} python files")

# 2. no old names left (outside comments)
OLD = [r"[\"']gw_sensitivity/", r"[\"']glade_plus_data/", r"Path\(\"\./gw_sensitivity",
       r"[\"'](?:\./)?schechter_completeness\.npz", r"[\"']mag_limit\.txt", r"[\"']glade_plus_with_mag\.h5",
       r"[\"']glade_plus_clean\.h5", r"Path\(\"data\"\)", r"Path\(\"bad_data\"\)", r"default=\"data\"",
       r"open\(\s*[\"']joint_pipeline_full\.py", r"pipline/gw_data", r"[\"']data/\*/"]
print("[2] old-style paths still present:")
n_old = 0
for f in files:
    for i, line in enumerate(open(f), 1):
        code = line.split("#", 1)[0] if f.endswith(".py") else line
        for pat in OLD:
            if re.search(pat, code):
                print(f"    OLD-NAME  {f}:{i}: {line.strip()[:100]}"); n_old += 1; break
print("    none" if n_old == 0 else f"    {n_old} line(s)")
bad += n_old

# 3. every data/... path named in the code exists
print("[3] data paths named in the code:")
seen = {}
for f in files:
    for m in re.finditer(r"[\"'](data/[A-Za-z0-9_./*+\-]+)", open(f).read()):
        seen.setdefault(m.group(1), f)
for p, f in sorted(seen.items()):
    p_clean = p.rstrip("/")
    ok = bool(glob.glob(p_clean)) if "*" in p_clean else os.path.exists(p_clean) or os.path.isdir(p_clean)
    if not ok and p_clean.endswith("_"):          # a name prefix split over two strings
        ok = bool(glob.glob(p_clean + "*"))
    print(f"    {'OK     ' if ok else 'MISSING'}  {p}   (first used in {f})")
    bad += (not ok)

# 4. folders the layout needs
print("[4] layout:")
for d in ["data/glade", "data/strain/events", "data/gw_bad_data", "data/injections", "pipeline", "data_prep"]:
    ok = os.path.isdir(d); bad += (not ok)
    print(f"    {'OK     ' if ok else 'MISSING'}  {d}/")
n_ev = len(glob.glob("data/strain/events/*/metadata.json"))
print(f"    events with metadata.json: {n_ev}"); bad += (n_ev == 0)

# 5. no shortcuts with old names at the top (they would hide mistakes)
leftover = [x for x in ["gw_sensitivity", "glade_plus_data", "metadata", "skymaps", "bad_data",
                        "schechter_completeness.npz", "mag_limit.txt", "glade_plus_with_mag.h5"]
            if os.path.lexists(x)]
print("[5] old names at the top folder:", leftover or "none")
bad += len(leftover)

print("\nALL PATHS OK" if bad == 0 else f"\n{bad} problem(s) -- paste this output")
sys.exit(1 if bad else 0)
