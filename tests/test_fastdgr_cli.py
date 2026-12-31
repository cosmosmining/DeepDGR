"""FastDGR end to end on a tiny synthetic benchmark, through its CLI (dgr_fast.py main):
load + candidate pool -> exactness gate against model.objective_function (--verify) -> fast optimisation ->
best-of-K rounding -> audited discrete refinement (--audit) -> CUGR2 guide -> teacher targets (--save_target).
Then the guide writers: util.write_CUGR_input (the original writer) and guide_writer.py's parity mode must write
the same set of patterns for the same distribution."""
import contextlib
import io
import json
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"


def _parse_guide(path):
    """CUGR2 -dgr guide -> set of ((net, net id, child pin), turning points) entries."""
    out, cur, pts = set(), None, []
    for ln in open(path).read().split("\n"):
        t = ln.split()
        if not t:
            continue
        if len(t) == 3:
            if cur is not None:
                out.add((cur, tuple(pts)))
            cur, pts = (t[0], t[1], t[2]), []
        else:
            pts.append((int(t[0]), int(t[1])))
    if cur is not None:
        out.add((cur, tuple(pts)))
    return out


def test_dgr_fast_cli_end_to_end():
    with C.workdir() as d:
        torch.save(C.tiny_results(seed=6, n_nets=14), os.path.join(d, "toy.pt"))
        script = os.path.join(C.ROOT, "dgr_fast.py")
        buf = io.StringIO()
        with C.argv([script, "--data_path", os.path.join(d, "toy.pt"), "--iter", "60", "--min_iter", "20",
                     "--check_every", "10", "--rounding_k", "4", "--refine_passes", "2", "--verify", "--audit",
                     "--save_target", os.path.join(d, "t.npz"), "--out_dir", os.path.join(d, "out")]):
            with contextlib.redirect_stdout(buf):
                runpy.run_path(script, run_name="__main__")
        log = buf.getvalue()
        assert "verify gate PASS" in log, log[-2000:]
        rep = json.load(open(os.path.join(d, "out", "toy_FAST.json")))
        run = rep["runs"][0]
        assert run["discrete_refined"]["total"] <= run["discrete_rounded"]["total"] + 1e-6, run
        guide = os.path.join(d, "CUGR2_guide", "CUgr_toy_FAST.txt")
        entries = _parse_guide(guide)
        assert entries, "empty guide"
        # an entry is "<net> <net id> <child pin>" followed by the pattern's turning points (none for a straight run)
        assert all(0 <= x < 10 and 0 <= y < 9 for _, pts in entries for x, y in pts)
        t = np.load(os.path.join(d, "t.npz"))
        assert set(t.files) >= {"probabilities", "logits", "selected", "p_index"}
        assert t["probabilities"].shape[0] == int(t["p_index"][-1]) == rep["n_candidates"]


def test_guide_writer_parity_with_util():
    import util as dgr_util
    from fastdgr_core import seg_softmax
    from guide_writer import write_guide_mode
    P = C.tiny_problem(seed=7)
    full, pre, pool = P["full"], P["pre"], P["pool"]
    (_pi, p_index_full, p2pat, *_r) = P["tup"]
    g = torch.Generator().manual_seed(0)
    p = seg_softmax(torch.randn(full.n, generator=g) * 3.0, full.seg, full.S)
    sel = torch.zeros(full.S, dtype=torch.long)
    with C.workdir():
        os.makedirs("CUGR2_guide")
        for thr in (1.0, 0.8):
            with contextlib.redirect_stdout(io.StringIO()):
                dgr_util.write_CUGR_input(pre["RouteNets"], p, p_index_full, pool, p2pat, "par", thr)
            write_guide_mode("gw.txt", pre["RouteNets"], pool, p2pat, full, p, sel, mode="threshold",
                             select_threshold=thr)
            a, b = _parse_guide("CUGR2_guide/CUgr_par.txt"), _parse_guide("gw.txt")
            assert a and a == b, (thr, len(a), len(b), sorted(a ^ b)[:3])
