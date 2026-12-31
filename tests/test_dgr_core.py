"""Core DGR step on a tiny synthetic benchmark (generate_scratch_benchmarks.build_results: 10 x 9 G-cells, 12 nets).

1. the in-process loop of main_stochastic.py: candidate pool -> model.Net -> model.objective_function -> RMSprop;
2. the FastDGR objective equals model.objective_function (dgr_fast.verify_against_model, values) and its gradient;
3. main_stochastic.py itself, as a script (CLI), on the toy .pt: it writes the CUGR2 guide, step1.csv and the
   --save_target teacher file that the supervised GNN pipeline consumes."""
import contextlib
import io
import os
import runpy
import sys
import tracemalloc
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"   # the benchmark .pt holds pickled data.Net objects
torch.manual_seed(0)


def _model_inputs(P):
    pre = P["pre"]
    a = pre["args"]
    (p_index, p_index_full, p2pat, hor, ver, wl, via_info, *_rest) = P["tup"]
    shim = SimpleNamespace(use_ilp_metric=False, add_via=True, via_layer=float(a.via_layer), act="sigmoid",
                           act_scale=0.5, celu_alpha=2.0)
    hor_el = torch.tensor(np.asarray(pre["edge_length"][0]), dtype=torch.float32).reshape(1, -1)
    ver_el = torch.tensor(np.asarray(pre["edge_length"][1]), dtype=torch.float32).reshape(-1, 1)
    hpd = torch.tensor(np.asarray(pre["hor_pin_demand"]), dtype=torch.float32)
    vpd = torch.tensor(np.asarray(pre["ver_pin_demand"]), dtype=torch.float32)
    return (pre["RoutingRegion"], hor, ver, wl, via_info, shim, hpd, vpd, hor_el, ver_el,
            pre["min_ulsc"], pre["m2_pitch"], p_index)


def test_net_objective_rmsprop_steps():
    import model
    P = C.tiny_problem(seed=1)
    rr, hor, ver, wl, via_info, shim, hpd, vpd, hor_el, ver_el, ulsc, m2, p_index = _model_inputs(P)
    net = model.Net(p_index, pattern_level=1, device="cpu", use_gumble=True)
    opt = torch.optim.RMSprop(net.parameters(), lr=0.8)
    p0 = net.p.detach().clone()
    losses = []
    for _ in range(5):
        p, cand_p, tree_p = net.forward(1.0, 1.0)
        of, via, wlc, mo, _h, _v = model.objective_function(rr, hor, ver, wl, via_info, p, shim, hpd, vpd,
                                                            hor_el, ver_el, ulsc, m2)
        loss = of * 1.0 + wlc * 0.5 + via * 4.0           # main_stochastic.py's total cost, epoch_iter = 1
        opt.zero_grad()
        loss.backward()
        assert torch.isfinite(net.p.grad).all()
        opt.step()
        losses.append(float(loss))
    assert all(np.isfinite(losses)), losses
    assert not torch.equal(p0, net.p.detach()), "the logits did not move"
    seg = net.p_full_index
    sums = torch.zeros(int(seg.max()) + 1).index_add_(0, seg, net.forward(1.0, 1.0)[0].detach())
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), "per-subnet probabilities must sum to 1"


def test_fast_objective_equals_model():
    import model
    import dgr_fast as DF
    from fastdgr_core import seg_softmax
    P = C.tiny_problem(seed=2)
    full, args, pre = P["full"], P["args"], P["pre"]
    (_pi, _pif, _p2p, hor, ver, wl, via_info, *_r) = P["tup"]
    logits = DF.init_logits(full, 0)
    DF.verify_against_model(args, pre, full, hor, ver, wl, via_info, logits)   # raises if rel. error > 1e-4
    rr, hor, ver, wl, via_info, shim, hpd, vpd, hor_el, ver_el, ulsc, m2, _ = _model_inputs(P)
    z1 = logits.clone().requires_grad_(True)
    p1 = seg_softmax(z1 - z1.max(), full.seg, full.S)
    of, via, wlc, _ = full.objective_full(p1)
    (of + 0.5 * wlc + 4.0 * via).backward()
    z2 = logits.clone().requires_grad_(True)
    p2 = seg_softmax(z2 - z2.max(), full.seg, full.S)
    r = model.objective_function(rr, hor, ver, wl, via_info, p2, shim, hpd, vpd, hor_el, ver_el, ulsc, m2)
    (r[0] + 0.5 * r[2] + 4.0 * r[1]).backward()
    err = float((z1.grad - z2.grad).abs().max())
    scale = float(z2.grad.abs().max())
    assert err <= 1e-5 * scale + 1e-6, (err, scale)          # float32 sums of ~1e5-sized terms


def test_main_stochastic_cli_writes_guide_and_targets():
    with C.workdir() as d:
        torch.save(C.tiny_results(seed=3), os.path.join(d, "toy.pt"))
        buf = io.StringIO()
        script = os.path.join(C.ROOT, "main_stochastic.py")
        with C.argv([script, "--data_path", os.path.join(d, "toy.pt"), "--iter", "10", "--output_name", "T",
                     "--select_threshold", "0.9", "--save_target", os.path.join(d, "teacher.npz")]):
            with contextlib.redirect_stdout(buf):
                runpy.run_path(script, run_name="__main__")
        tracemalloc.stop()                                   # main_stochastic.py starts it
        out = buf.getvalue()
        guide = os.path.join(d, "CUGR2_guide", "CUgr_toy_T.txt")
        assert os.path.getsize(guide) > 0, out[-2000:]
        lines = open(guide).read().split("\n")
        heads = [ln.split() for ln in lines if ln.startswith("snet_")]
        assert heads and all(len(h) == 3 for h in heads)    # "<net name> <net id> <child pin index>", then x y lines
        assert os.path.getsize(os.path.join(d, "step1.csv")) > 0
        t = np.load(os.path.join(d, "teacher.npz"))
        n = int(torch.load(os.path.join(d, "tmp", "toy_p_index.pt"))[0][-1])
        assert t["probabilities"].shape == (n,), (t["probabilities"].shape, n)
        assert "best cost" in out
