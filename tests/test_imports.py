"""Every root-level module byte-compiles; every module that is safe to import (no work at import time) imports.

The script-style files (main_stochastic, data_process_CUGR2, make_*, test.py, test_fastdgr, test_ispd24_adapter,
verify_numbers) keep their work under `if __name__ == "__main__":`, so they import too; tests/test_dgr_core.py,
test_warmstart.py and test_selftests.py run them as scripts. test.py (Ray Tune) needs the optional ray package when run."""
import os
import py_compile
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

SCRIPT_STYLE = set()    # since the import guards every file under `if __name__ == "__main__":`; nothing runs at import any more


def _modules():
    return sorted(f[:-3] for f in os.listdir(C.ROOT) if f.endswith(".py"))


def test_all_modules_compile():
    bad = []
    with tempfile.TemporaryDirectory() as d:
        for m in _modules():
            try:
                py_compile.compile(os.path.join(C.ROOT, m + ".py"), cfile=os.path.join(d, m + ".pyc"), doraise=True)
            except py_compile.PyCompileError as e:
                bad.append(f"{m}: {e.msg.strip().splitlines()[-1]}")
    assert not bad, bad
    assert len(_modules()) >= 60, len(_modules())


def test_import_safe_modules_import():
    cwd, argv = os.getcwd(), sys.argv[:]
    bad = []
    try:
        for m in _modules():
            if m in SCRIPT_STYLE:
                continue
            sys.argv = [m + ".py"]
            try:
                __import__(m)
            except Exception as e:  # report every failure, not only the first
                bad.append(f"{m}: {type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}")
            finally:
                os.chdir(cwd)       # run_step1_cross_e2e_64_3 changes directory at import
    finally:
        sys.argv = argv
    assert not bad, "\n".join(bad)


def test_script_style_list_is_current():
    missing = sorted(SCRIPT_STYLE - set(_modules()))
    assert not missing, missing


def test_missing_torch_scatter_gives_a_clear_importerror():
    """model.py, util.py, main_stochastic.py and deepdgr_e2e.py name the missing package and how to get it."""
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        raise C.Skip("torch is not installed")
    spec = importlib.util.find_spec("torch_scatter")
    if spec is not None and "shims" not in (spec.origin or ""):
        raise C.Skip("the real torch_scatter is installed here")
    import subprocess
    code = "import sys; sys.path[:] = [p for p in sys.path if 'shims' not in p]; sys.path.insert(0, %r); import model" % C.ROOT
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=7)
    assert r.returncode != 0 and "ImportError" in r.stderr and "torch_scatter" in r.stderr and "requirements.txt" in r.stderr, r.stderr[-600:]


def test_seaborn_is_optional_at_import():
    """util.py, make_pareto.py and plot_scatter12_pro.py import seaborn only inside the function that draws."""
    for m in ("util.py", "make_pareto.py", "plot_scatter12_pro.py"):
        src = open(os.path.join(C.ROOT, m)).read()
        top = [l for l in src.splitlines() if l.startswith(("import seaborn", "from seaborn"))]
        assert not top, (m, top)


def test_main_stochastic_rejects_iter_below_10():
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        raise C.Skip("torch is not installed")
    import subprocess
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p.endswith("shims")))   # test-only stand-ins
    r = subprocess.run([sys.executable, os.path.join(C.ROOT, "main_stochastic.py"), "--data_path", "x.pt", "--iter", "5"],
                       capture_output=True, text=True, timeout=7, cwd=tempfile.gettempdir(), env=env)
    assert r.returncode == 2 and "--iter must be at least 10" in r.stderr, (r.returncode, r.stderr[-400:])
