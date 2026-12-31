"""The GNN -> DGR hand-off: --warmstart_file of main_stochastic.py and dgr_fast.load_warmstart.

A warm-start .npz holds per-candidate `logits` or `probabilities` in the candidate order of the DGR pool
(p_index). main_stochastic.py centres them per subnet, clamps to [-5, 5] and starts from them; a file of the wrong
length is skipped with a warning (checked here through dgr_fast.load_warmstart, which also accepts the
`best_logits` key)."""
import contextlib
import io
import os
import runpy
import sys
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"


def test_main_stochastic_loads_warmstart():
    import data as dgr_data
    import util as dgr_util
    from generate_e2e_graphs import preprocess_results
    with C.workdir() as d:
        res = C.tiny_results(seed=4)
        torch.save(res, os.path.join(d, "toy.pt"))
        pre = preprocess_results(torch.load(os.path.join(d, "toy.pt")))
        a = pre["args"]
        pool = dgr_util.get_initial_candidate_pool(pre["RouteNets"], a.xmax, a.ymax, device="cpu",
                                                   edge_length=pre["edge_length"], pattern_level=1, max_z=10,
                                                   z_step=3, c_step=3, max_c=20, max_c_out_ratio=5)
        n = int(dgr_data.process_pool(pool, a.xmax, a.ymax, device="cpu")[0][-1])
        rng = np.random.RandomState(0)
        np.savez(os.path.join(d, "ws.npz"), logits=rng.randn(n).astype(np.float32))
        script = os.path.join(C.ROOT, "main_stochastic.py")
        buf = io.StringIO()
        # --iter must be >= 10: main_stochastic.py takes iter % (iter // 10) (upstream behaviour)
        with C.argv([script, "--data_path", os.path.join(d, "toy.pt"), "--iter", "10", "--output_name", "ws",
                     "--warmstart_file", os.path.join(d, "ws.npz")]):
            with contextlib.redirect_stdout(buf):
                runpy.run_path(script, run_name="__main__")
        tracemalloc.stop()
        out = buf.getvalue()
        assert "Warmstart loaded" in out, out[-1500:]
        assert os.path.getsize(os.path.join(d, "CUGR2_guide", "CUgr_toy_ws.txt")) > 0


def test_dgr_fast_load_warmstart_keys():
    import dgr_fast as DF
    from fastdgr_core import seg_softmax
    P = C.tiny_problem(seed=5)
    full = P["full"]
    z = torch.randn(full.n)
    with C.workdir() as d:
        np.savez("a.npz", logits=z.numpy())
        np.savez("b.npz", best_logits=z.numpy())
        p = seg_softmax(z, full.seg, full.S).numpy()
        np.savez("c.npz", probabilities=p)
        np.savez("d.npz", logits=np.zeros(full.n + 1, dtype=np.float32))
        la, lb, lc = (DF.load_warmstart(os.path.join(d, f), full) for f in ("a.npz", "b.npz", "c.npz"))
        assert la is not None and lb is not None and lc is not None
        pa, pc = (seg_softmax(x, full.seg, full.S) for x in (la, lc))
        assert torch.allclose(pa, pc, atol=1e-4), "logits and probabilities of one distribution must agree"
        assert DF.load_warmstart(os.path.join(d, "d.npz"), full) is None, "a wrong-length file must be rejected"
