"""tests/run_tests.py - a stdlib stand-in for `pytest -q` (no pytest needed).

    python tests/run_tests.py                       # every tests/test_*.py, each in its own python process
    python tests/run_tests.py tests/test_gnn.py     # one file, inside this process

A test file is imported, every top-level function named test_* is called, and one line is printed per
failure plus a summary line in the pytest form "N passed, M failed in S s". Exit 0 when all pass.
Arguments that do not end in .py are ignored here and handed unchanged to the child processes (useful for
tagging the command line of every child, e.g. for a process watcher)."""
import glob
import importlib.util
import os
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))


def run_file(path):
    t0 = time.time()
    path = os.path.abspath(path)
    sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as e:                      # an optional dependency is absent: skip the file, do not fail it
        if getattr(e, "name", None) in ("torch", "torch_geometric", "torch_scatter", "seaborn", "numpy", "scipy", "matplotlib"):
            print("%s: SKIPPED, optional package %s is not installed" % (os.path.basename(path), e.name))
            return 0
        raise
    names = [n for n in sorted(vars(mod)) if n.startswith("test_") and callable(getattr(mod, n))]
    ok = bad = skipped = 0
    for n in names:
        try:
            getattr(mod, n)()
            ok += 1
        except Exception as e:
            if type(e).__name__ == "Skip":          # _common.Skip: an optional dependency is absent
                skipped += 1
                print("SKIPPED %s::%s (%s)" % (os.path.basename(path), n, e))
                continue
            bad += 1
            print("FAILED %s::%s" % (os.path.basename(path), n))
            traceback.print_exc(limit=4)
    print("%d passed, %d failed, %d skipped in %.2fs" % (ok, bad, skipped, time.time() - t0))
    return 0 if bad == 0 else 1


def run_all(extra):
    files = sorted(glob.glob(os.path.join(HERE, "test_*.py")))
    total_bad = 0
    t0 = time.time()
    for f in files:
        t1 = time.time()
        r = subprocess.run([sys.executable, os.path.abspath(__file__), f] + extra,
                           capture_output=True, text=True)
        last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
        status = "ok" if r.returncode == 0 else "FAIL"
        print("%-28s %-4s %6.2fs  %s" % (os.path.basename(f), status, time.time() - t1, last))
        if r.returncode != 0:
            total_bad += 1
            print(r.stdout[-3000:])
            print(r.stderr[-3000:])
    print("%d files, %d failed in %.2fs" % (len(files), total_bad, time.time() - t0))
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    tests = [a for a in sys.argv[1:] if a.endswith(".py")]
    extra = [a for a in sys.argv[1:] if not a.endswith(".py")]
    if len(tests) == 1:
        sys.exit(run_file(tests[0]))
    if tests:
        sys.exit(max(run_file(t) for t in tests))
    sys.exit(run_all(extra))
