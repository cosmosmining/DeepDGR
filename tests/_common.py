"""Shared helpers for tests/test_*.py (stdlib + numpy/torch only; no pytest).

* puts the repo root on sys.path, and tests/shims only for packages that are missing
  (torch_scatter, seaborn; see tests/shims/README.md);
* builds tiny synthetic routing instances with generate_scratch_benchmarks.build_results, the same
  results-dict format that data_process_CUGR2.py writes for a real benchmark;
* runs a block of code inside a private temporary working directory, because the DGR scripts write
  ./tmp, ./CUGR2_guide and step1.csv relative to the current directory.
"""
import contextlib
import importlib.util
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIMS = os.path.join(ROOT, "tests", "shims")


class Skip(Exception):
    """Raised by a test whose optional dependency (torch, torch_scatter, seaborn, a native library) is absent; the
    runner (tests/run_tests.py) counts it as skipped, not failed."""


def skip_unless_module(name):
    import importlib.util
    if importlib.util.find_spec(name) is None:
        raise Skip("optional package %s is not installed" % name)


def setup_path():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    for mod in ("torch_scatter", "seaborn"):
        if importlib.util.find_spec(mod) is None and SHIMS not in sys.path:
            sys.path.append(SHIMS)          # appended: an installed package always wins


setup_path()


@contextlib.contextmanager
def workdir(prefix="deepdgr_test_"):
    """chdir into a fresh temp dir; restore cwd and remove the dir afterwards."""
    old = os.getcwd()
    d = tempfile.mkdtemp(prefix=prefix)
    os.chdir(d)
    try:
        yield d
    finally:
        os.chdir(old)
        shutil.rmtree(d, ignore_errors=True)


@contextlib.contextmanager
def argv(args):
    old = sys.argv[:]
    sys.argv = list(args)
    try:
        yield
    finally:
        sys.argv = old


def tiny_results(seed=0, xmax=10, ymax=9, n_nets=12):
    """A routable toy benchmark in the .pt format of data_process_CUGR2.py (4 layers)."""
    import numpy as np
    from generate_scratch_benchmarks import build_results
    res, _stats = build_results(np.random.RandomState(seed), xmax, ymax, n_nets,
                                utilization=0.6, num_layer=4, max_pins=4)
    return res


def tiny_problem(seed=0, xmax=10, ymax=9, n_nets=12):
    """tiny_results -> candidate pool -> FastDGR FullProblem, the way generate_scratch_benchmarks.certify does."""
    import copy
    from types import SimpleNamespace
    import data as dgr_data
    import util as dgr_util
    from generate_e2e_graphs import preprocess_results
    from dgr_fast import build_full_problem

    res = tiny_results(seed, xmax, ymax, n_nets)
    pre = preprocess_results(copy.deepcopy(res))
    a = pre["args"]
    pool = dgr_util.get_initial_candidate_pool(
        pre["RouteNets"], a.xmax, a.ymax, device="cpu", edge_length=pre["edge_length"],
        pattern_level=1, max_z=10, z_step=3, c_step=3, max_c=20, max_c_out_ratio=5)
    tup = dgr_data.process_pool(pool, a.xmax, a.ymax, device="cpu")
    (p_index, p_index_full, p2pat, hor, ver, wl, via_info, *_rest) = tup
    args = SimpleNamespace(device="cpu", act="sigmoid", act_scale=0.5, celu_alpha=2.0, iter=20, t=1.0,
                           use_gumble=True, overflow_coeff=1.0, wl_coeff=0.5, via_coeff=4.0,
                           optimizer="rmsprop", lr=0.8, weight_decay=0.0, beta1=0.9, check_every=10,
                           freeze_thresh=0.995, prune_eps=0.02, patience=4, min_iter=10, rel_tol=1e-4,
                           seed=seed)
    full = build_full_problem(args, pre, p_index, hor, ver, wl, via_info)
    return dict(res=res, pre=pre, pool=pool, tup=tup, full=full, args=args)
