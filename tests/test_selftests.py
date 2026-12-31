"""The repository's own CPU self-test scripts, run in this process on their built-in tiny inputs:
test_fastdgr.py (FastDGR exactness: SpMV, objective == model.objective_function, fold / freeze / prune, discrete
scorer and refinement, guide writers), test_ispd24_adapter.py (ISPD 2024 .cap/.net adapter) and verify_numbers.py
(every number of the warm-start report re-derived from the shipped RESULTS/*.csv)."""
import contextlib
import io
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"


def _run_script(name):
    path = os.path.join(C.ROOT, name)
    buf = io.StringIO()
    code = 0
    with C.workdir(), C.argv([path]), contextlib.redirect_stdout(buf):
        try:
            runpy.run_path(path, run_name="__main__")
        except SystemExit as e:
            code = e.code or 0
    return code, buf.getvalue()


def test_fastdgr_selftest_script():
    code, out = _run_script("test_fastdgr.py")
    assert code == 0 and " 0 failed" in out, out[-2500:]


def test_ispd24_adapter_selftest_script():
    code, out = _run_script("test_ispd24_adapter.py")
    assert code == 0 and " 0 failed" in out, out[-2500:]


def test_verify_numbers_against_shipped_csvs():
    code, out = _run_script("verify_numbers.py")
    assert code == 0 and "ALL CHECKS PASS" in out, out[-2500:]
