#!/usr/bin/env python3
"""
trace_usage.py -- which functions in this repo does a real pipeline run actually call?

Runs exactly what pipeline/run_ns.py does for one event (strain + catalogue + selection
likelihood, nested sampling, saving), then combine/combine_nuisance_free.py on that posterior,
while Python's built-in profiler hook records every call into a file of this repo.
None of the repo's files are changed. Run on a GPU node via tests/trace_usage.sh:

    sbatch --export=ALL,EVENT_NAME=GW150914        tests/trace_usage.sh
    sbatch --export=ALL,EVENT_NAME=GW190412_053044 tests/trace_usage.sh
      -> results_trace/<event>/used_functions.json (+ a small posterior, ignored by git)

Then, on the login node, the report (merges all runs given):
    python tests/trace_usage.py --report results_trace/*/used_functions.json

N_LIVE defaults to 50 here: which functions run does not depend on how long it samples.
"""
import ast, glob, json, os, sys, threading

ROOT = os.path.abspath(os.getcwd())
CODE_DIRS = ["pipeline", "data_prep", "combine", "diagnostics", "tests", "slurm"]


# ------------------------------------------------------------------ recording
def record_run():
    if not os.path.isfile("pipeline/run_ns.py"):
        sys.exit("STOP: run from the repo's top folder.")
    event = os.environ.setdefault("EVENT_NAME", "GW150914")
    os.environ.setdefault("N_LIVE", "50")
    out = os.path.abspath(os.environ.setdefault("OUTPUT_DIR", f"results_trace/{event}"))
    if os.path.exists(os.path.join(out, "posteriors", f"{event}_posterior.pkl")):
        sys.exit(f"STOP: {out} already has a posterior (run_ns.py would skip). Remove that folder first.")

    used = set()
    prefix = ROOT + os.sep

    def hook(frame, ev, arg):
        if ev == "call":
            co = frame.f_code
            fn = co.co_filename
            if fn.startswith(prefix):
                used.add((os.path.relpath(fn, ROOT), co.co_qualname))

    sys.setprofile(hook)
    threading.setprofile(hook)
    status = {}
    try:
        # pipeline/run_ns.py, with ONE change made in memory only: the exec of
        # joint_pipeline_full.py is given its real file name so its calls are attributed to it.
        src = open("pipeline/run_ns.py").read()
        old = 'exec(open("pipeline/joint_pipeline_full.py").read())'
        if src.count(old) != 1:
            sys.exit("STOP: run_ns.py no longer contains the expected exec line.")
        src = src.replace(old, 'exec(compile(open("pipeline/joint_pipeline_full.py").read(), '
                               'os.path.abspath("pipeline/joint_pipeline_full.py"), "exec"))')
        g = {"__name__": "__main__", "__file__": os.path.abspath("pipeline/run_ns.py")}
        exec(compile(src, os.path.abspath("pipeline/run_ns.py"), "exec"), g)
        status["pipeline"] = "ok"

        # combine step, run inside the output folder so it cannot overwrite anything else
        import runpy
        sys.path.insert(0, os.path.join(ROOT, "pipeline"))
        here = os.getcwd()
        os.chdir(out)
        sys.argv = ["combine_nuisance_free.py", "--posteriors-dir", "posteriors"]
        try:
            runpy.run_path(os.path.join(ROOT, "combine", "combine_nuisance_free.py"), run_name="__main__")
            status["combine"] = "ok"
        except SystemExit as e:
            status["combine"] = f"exit {e.code}"
        except Exception as e:
            status["combine"] = f"error: {type(e).__name__}: {e}"
        os.chdir(here)
    finally:
        sys.setprofile(None)
        threading.setprofile(None)
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, "used_functions.json")
        with open(path, "w") as f:
            json.dump({"event": event, "status": status, "used": sorted(used)}, f, indent=1)
        print(f"\n[trace_usage] {len(used)} repo functions called; status {status}; saved {path}")


# ------------------------------------------------------------------ report
def all_functions(path):
    """(qualname, line) of every module / function / method in a file, as Python names them."""
    tree = ast.parse(open(path).read())
    found = [("<module>", 1)]

    def walk(node, prefix):
        for n in ast.iter_child_nodes(node):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = prefix + n.name
                found.append((q, n.lineno))
                walk(n, q + ".<locals>.")
            elif isinstance(n, ast.ClassDef):
                walk(n, prefix + n.name + ".")
            else:
                walk(n, prefix)
    walk(tree, "")
    return found


def report(files):
    used, runs = set(), []
    for p in files:
        d = json.load(open(p))
        runs.append(f"{d['event']} {d['status']}")
        used |= {tuple(x) for x in d["used"]}
    print("Runs merged:")
    for r in runs:
        print("  ", r)
    print("\nLegend: + called   - never called   (lambdas/comprehensions not listed)\n")
    totals = {}
    for d in CODE_DIRS:
        for path in sorted(glob.glob(f"{d}/*.py")):
            funcs = all_functions(path)
            hit = [(q, l) for q, l in funcs if (path, q) in used]
            n_def = len(funcs) - 1
            n_hit = len([h for h in hit if h[0] != "<module>"])
            ran = (path, "<module>") in used
            tag = "USED" if ran else ("NOT RUN in a pipeline run" if d in ("data_prep", "diagnostics", "tests")
                                      else "NOT RUN")
            print(f"=== {path}   [{tag}]   functions called {n_hit}/{n_def}")
            if ran:
                for q, l in funcs[1:]:
                    print(f"   {'+' if (path, q) in used else '-'} {q}  (line {l})")
            totals[d] = totals.get(d, 0) + (1 if ran else 0)
    print("\nNote: data_prep/ (except event_ref_params.py), diagnostics/ and tests/ are separate "
          "tools run by hand, so 'NOT RUN' there is expected, not a sign they are useless.")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report(sys.argv[sys.argv.index("--report") + 1:])
    else:
        record_run()
