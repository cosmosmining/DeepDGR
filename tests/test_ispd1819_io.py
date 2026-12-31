"""ISPD 2018/2019 new flow, model and I/O layer (built-in toy inputs; the official evaluator part of
ispd1819_to_igr's self-test runs only when ISPD24_EVALUATOR points to the binary):
ispd1819_to_igr.py --self_test (CUGR2 model dump -> ISPD 2024 .cap/.net, CUGR2-exact metrics, guide <-> route
round trip, CUGR2 via demand) and the self-tests of the helpers it and ispd1819_gropt.py import
(ispd25_adapter, route_export, congestion_breakdown)."""
import contextlib
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402


def _call(fn):
    buf = io.StringIO()
    with C.workdir(), contextlib.redirect_stdout(buf):
        rc = fn()
    return rc, buf.getvalue()


def test_ispd1819_to_igr_selftest():
    import ispd1819_to_igr
    rc, out = _call(ispd1819_to_igr.self_test)
    assert rc == 0 and "SELF-TEST PASS" in out, out[-2500:]


def test_helper_selftests():
    import congestion_breakdown
    import ispd25_adapter
    import route_export
    for mod in (ispd25_adapter, route_export, congestion_breakdown):
        _rc, out = _call(mod.self_test)          # these raise AssertionError on a failed check
        assert "[PASS]" in out and "FAIL" not in out, (mod.__name__, out[-1500:])
