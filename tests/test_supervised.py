"""Supervised warm-start pipeline in miniature (the parts of train_distributed.py that need no GPU and no workers):
a compact graph file (grid_x, candidate_x, edges for the 4 edge types, target = a DGR teacher distribution,
p_index) -> discover_files / CompactGraphDataset -> DeepDGR_GNN trained with the per-subnet KL loss ->
export_warmstart (.npz with logits, probabilities, p_index) -> accepted by dgr_fast.load_warmstart for the same
problem. The teacher here is a short FastDGR run on the toy problem (the real one is main_stochastic.py
--save_target, 2000 iterations)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402


def test_compact_graph_kl_training_and_export():
    import dgr_fast as DF
    import e2e_stream as ES
    import train_distributed as TD
    torch.manual_seed(0)
    P = C.tiny_problem(seed=10)
    full, args = P["full"], P["args"]
    ap, _cont, _it, _s, _log = DF.optimize(full, DF.init_logits(full, 0), args)   # the "teacher"
    target = ap.expand_full().detach().float()
    xd, ei, gin, cin = ES.derive_graph_from_full(full)
    with C.workdir() as d:
        os.makedirs(os.path.join(d, "toybench"))
        f = os.path.join(d, "toybench", "toy_v0_compact.pt")
        torch.save({"grid_x": xd["grid"].half(), "candidate_x": xd["candidate"].half(),
                    "edges": {et: e.to(torch.int32) for et, e in ei.items()},
                    "target": target, "p_index": full.p_index.to(torch.int32)}, f)
        files = TD.discover_files(d, "toybench")
        assert files == [f]
        s = TD.CompactGraphDataset(files)[0]
        model = TD.DeepDGR_GNN(grid_in=gin, cand_in=cin, hidden=64, num_layers=3)
        x = {"grid": s["grid_x"], "candidate": s["candidate_x"]}
        with torch.no_grad():
            model(x, s["edge_index_dict"])                  # lazy weights, as train_distributed.py does
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        losses = []
        for _ in range(25):
            loss = TD.subnet_kl_loss(model(x, s["edge_index_dict"]), s["target"], s["p_index"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        assert np.isfinite(losses).all() and losses[-1] < losses[0], losses
        ws = TD.export_warmstart(model, s, os.path.join(d, "ws.npz"), "cpu")
        z = np.load(ws)
        pi = z["p_index"]
        sums = np.add.reduceat(z["probabilities"], pi[:-1])[np.diff(pi) > 0]
        assert np.allclose(sums, 1.0, atol=1e-5)
        logits0 = DF.load_warmstart(ws, full)
        assert logits0 is not None and logits0.shape == (full.n,)
