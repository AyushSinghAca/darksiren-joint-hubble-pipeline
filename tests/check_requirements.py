#!/usr/bin/env python3
"""
check_requirements.py -- compare env/requirements.txt with (a) what the repo's code
imports and (b) what is really installed in the active env (dsgw). Writes nothing.

Run from the repo's top folder with dsgw active:
    JAX_PLATFORMS=cpu python ~/check_requirements.py
"""
import ast, glob, json, os, re, sys
from importlib import metadata as md


def norm(n):
    return re.sub(r"[-_.]+", "-", n).lower()


# ---- 1. requirements.txt
req = {}  # norm name -> ("==", version) or ("git", url, commit)
for line in open("env/requirements.txt"):
    line = line.split("#")[0].strip()
    if not line:
        continue
    m = re.match(r"^([A-Za-z0-9_.\-]+)\s*@\s*git\+(\S+?)@([0-9a-f]{40})$", line)
    if m:
        req[norm(m[1])] = ("git", m[2], m[3]); continue
    m = re.match(r"^([A-Za-z0-9_.\-]+)==(\S+)$", line)
    if m:
        req[norm(m[1])] = ("==", m[2]); continue
    print("  ?? cannot read requirements line:", line)

# ---- 2. what is installed
installed = {norm(d.metadata["Name"]): d for d in md.distributions()}


def git_commit(dist):
    try:
        info = json.loads(dist.read_text("direct_url.json") or "{}")
        return info.get("url", ""), info.get("vcs_info", {}).get("commit_id", "")
    except Exception:
        return "", ""


print("== A. every line of requirements.txt vs the installed env")
bad = 0
for name, spec in sorted(req.items()):
    d = installed.get(name)
    if d is None:
        print(f"  MISSING  {name}: in requirements but NOT installed"); bad += 1; continue
    if spec[0] == "==":
        ok = d.version == spec[1]
        print(f"  {'ok      ' if ok else 'DIFFERS '} {name:22s} req {spec[1]:12s} installed {d.version}")
    else:
        url, commit = git_commit(d)
        ok = commit == spec[2]
        print(f"  {'ok      ' if ok else 'DIFFERS '} {name:22s} req {spec[2][:10]}  installed "
              f"{commit[:10] or '(not from git: ' + d.version + ')'}  {url}")
    bad += not ok

# ---- 3. what the code imports
local = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob("*/*.py")}
std = set(sys.stdlib_module_names)
imports = {}
for p in glob.glob("*/*.py"):
    if p.startswith("data/"):
        continue
    for n in ast.walk(ast.parse(open(p).read())):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
               [n.module] if isinstance(n, ast.ImportFrom) and n.module and n.level == 0 else []
        for m in mods:
            top = m.split(".")[0]
            if top not in std and top not in local and top != "__future__":
                imports.setdefault(top, set()).add(p)

pkg2dist = md.packages_distributions()
print("\n== B. every package the code imports -> which installed package provides it")
for top in sorted(imports):
    dists = [norm(x) for x in pkg2dist.get(top, [])]
    where = ", ".join(sorted(imports[top]))[:70]
    if not dists:
        print(f"  NOT INSTALLED  import {top:14s} (used in {where})"); bad += 1
    elif any(x in req for x in dists):
        print(f"  ok             import {top:14s} -> {dists[0]}")
    else:
        d = installed[dists[0]]
        print(f"  NOT PINNED     import {top:14s} -> {dists[0]}=={d.version}   (used in {where})"); bad += 1

# ---- 4. env changed since the Dec 11 snapshot?
snap = "env/dsgw_pip_freeze.txt"
if os.path.exists(snap):
    old = {}
    for line in open(snap):
        m = re.match(r"^([A-Za-z0-9_.\-]+)(==| @ )(.+)$", line.strip())
        if m:
            old[norm(m[1])] = m[3]
    now = {n: d.version for n, d in installed.items()}
    changed = [n for n in old if n in now and old[n] != now[n] and " @ " not in old[n] and "git+" not in old[n]]
    added = sorted(set(now) - set(old))
    removed = sorted(set(old) - set(now))
    print(f"\n== C. installed env vs {snap}: {len(changed)} version changes, "
          f"{len(added)} added, {len(removed)} removed")
    for n in changed[:20]:
        print(f"  changed  {n}: {old[n]} -> {now[n]}")
    for n in added[:20]:
        print(f"  added    {n}=={now[n]}")
    for n in removed[:20]:
        print(f"  removed  {n}")

print("\nRESULT:", "ALL CONSISTENT" if bad == 0 else f"{bad} thing(s) to look at (lines not marked ok)")
