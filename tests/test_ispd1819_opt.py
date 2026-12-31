"""ISPD 2018/2019 new flow, optimisers (built-in synthetic models, CPU, a few seconds):
ispd1819_gropt.py (GR-only differentiable layer assignment, exact keep-best rounding),
ispd1819_gropt_dr.py (its DR-aware variant), ispd1819_rrr.py (negotiated-congestion rip-up and reroute with the
C A* core, compiled on first use with the system C compiler) and ispd1819_rrr_adm.py (the same with the per-edge
margin map of the B1 flow). The C core is built in a temporary folder here (ISPD1819_RRR_BUILD)."""
import contextlib
import io
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

_BUILD = tempfile.mkdtemp(prefix="rrr_build_")
os.environ["ISPD1819_RRR_BUILD"] = _BUILD


def _call(fn):
    buf = io.StringIO()
    with C.workdir(), contextlib.redirect_stdout(buf):
        rc = fn()
    return rc, buf.getvalue()


def test_gropt_selftest():
    import ispd1819_gropt
    rc, out = _call(ispd1819_gropt.self_test)
    assert rc == 0 and "SELF-TEST PASS" in out, out[-2500:]


def test_gropt_dr_selftest():
    import ispd1819_gropt_dr
    rc, out = _call(ispd1819_gropt_dr.self_test)
    assert rc == 0 and "SELF-TEST PASS" in out, out[-2500:]


def test_rrr_selftest():
    import ispd1819_rrr
    rc, out = _call(ispd1819_rrr.self_test)
    assert rc == 0 and "SELF-TEST PASS" in out, out[-2500:]


def test_rrr_adm_selftest():
    import ispd1819_rrr_adm
    try:
        rc, out = _call(ispd1819_rrr_adm.self_test)
    finally:
        shutil.rmtree(_BUILD, ignore_errors=True)
    assert rc == 0 and "SELF-TEST PASS" in out, out[-2500:]
