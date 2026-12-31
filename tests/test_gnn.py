"""DeepDGR_GNN (SAGEConv + HeteroConv, hidden 64, 3 layers) on a tiny heterogeneous routing graph.

Node types grid / candidate; edge types connects (grid-grid), passes_through (candidate-grid), influences
(grid-candidate), competes (candidate-candidate), built from a FastDGR problem by e2e_stream.derive_graph_from_full.
Checks: one forward/backward pass; the teacher-free end-to-end gradient (GNN logits -> per-subnet softmax ->
DGR objective -> GNN weights); the shipped checkpoint gnn_all6_robust.pth loads with no missing or unexpected key
into the three copies of the class (deepdgr_e2e.py, train_distributed.py, deepdgr_gnn_multi.py) and all three give
the same logits."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

import torch  # noqa: E402

CKPT = os.path.join(C.ROOT, "gnn_all6_robust.pth")
EDGE_TYPES = [("grid", "connects", "grid"), ("candidate", "passes_through", "grid"),
              ("grid", "influences", "candidate"), ("candidate", "competes", "candidate")]


def _graph(seed=8):
    import e2e_stream as ES
    P = C.tiny_problem(seed=seed)
    xd, ei, gin, cin = ES.derive_graph_from_full(P["full"])
    assert set(xd) == {"grid", "candidate"} and set(ei) == set(EDGE_TYPES)
    assert xd["candidate"].shape[0] == P["full"].n and xd["grid"].shape[0] == P["full"].xmax * P["full"].ymax
    return P["full"], xd, ei, gin, cin


def test_forward_backward_and_e2e_gradient():
    from deepdgr_e2e import DeepDGR_GNN
    from fastdgr_core import seg_softmax
    torch.manual_seed(0)
    full, xd, ei, gin, cin = _graph()
    gnn = DeepDGR_GNN(grid_in=gin, cand_in=cin, hidden=64, num_layers=3)
    logits = gnn(xd, ei)
    assert logits.shape == (full.n,) and torch.isfinite(logits).all()
    p = seg_softmax(logits, full.seg, full.S)
    of, via, wl, _ = full.objective_full(p)
    loss = of + 0.5 * wl + 4.0 * via                  # the DGR objective, no teacher labels
    loss.backward()
    grads = [q.grad for q in gnn.parameters() if q.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0, "no gradient reached the GNN weights"
    n_par = sum(q.numel() for q in gnn.parameters())
    # 3 layers x 4 SAGEConv x (lin_l 64x64 + bias 64, lin_r 64x64) + 2 input projections (4x64 + 64) + head (64 + 1)
    assert n_par == 3 * 4 * (64 * 64 + 64 + 64 * 64) + 2 * (4 * 64 + 64) + 65 == 99_777, n_par


def test_checkpoint_loads_into_all_three_class_copies():
    import deepdgr_e2e
    import deepdgr_gnn_multi
    import train_distributed
    full, xd, ei, gin, cin = _graph(seed=9)
    assert (gin, cin) == (4, 4)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    outs = []
    for cls in (deepdgr_e2e.DeepDGR_GNN, train_distributed.DeepDGR_GNN):
        m = cls(grid_in=4, cand_in=4, hidden=64, num_layers=3)
        with torch.no_grad():
            m(xd, ei)                                  # materialise the lazy SAGEConv((-1, -1)) weights
        res = m.load_state_dict(sd, strict=True)
        assert not res.missing_keys and not res.unexpected_keys
        m.eval()
        with torch.no_grad():
            outs.append(m(xd, ei))
    h = deepdgr_gnn_multi.HeteroGNN((["grid", "candidate"], EDGE_TYPES), 64, 3)
    with torch.no_grad():
        h(xd, ei)
    res = h.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    h.eval()
    with torch.no_grad():
        outs.append(h.out(h(xd, ei)["candidate"]).squeeze(-1))
    assert outs[0].shape == (full.n,) and torch.isfinite(outs[0]).all()
    for o in outs[1:]:
        assert torch.allclose(outs[0], o, atol=1e-5), float((outs[0] - o).abs().max())
    assert float(outs[0].std()) > 0, "the trained model should not give constant logits"
