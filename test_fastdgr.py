#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_fastdgr.py — CPU self-tests for the FastDGR stack (fastdgr_core.py,
discrete_refine.py, generate_synthetic_v2.py transforms, dgr_fast warm-start
loader).  Run BEFORE burning SUs:

    python3 test_fastdgr.py

No GPU, no benchmark data needed.  Exactness claims of
FASTDGR_PROPOSAL.md are *checked*, not argued:
  - SpMV forward/backward == torch.matmul on COO
  - fast objective == model.objective_function (values + all components)
  - fold (width-1 + freeze) preserves objective values AND gradients
  - prune == sending dropped logits to -inf
  - discrete scorer == dense brute force; refinement is monotone + audited
"""
if __name__ == "__main__":   # guard: importing this file must not run it

    import os
    import sys
    import tempfile
    import time
    from types import SimpleNamespace

    import numpy as np
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(0)

    from fastdgr_core import (ActiveProblem, ColMatrix, FullProblem,
                              make_optimizer, seg_softmax)
    from discrete_refine import (best_of_k_rounding, blend_distribution,
                                 build_state, refine, score_state,
                                 selection_to_distribution)

    PASS = 0
    FAIL = 0


    def check(name, cond):
        global PASS, FAIL
        if cond:
            PASS += 1
            print(f"  [ok] {name}")
        else:
            FAIL += 1
            print(f"  [FAIL] {name}")


    def close(a, b, rtol=1e-4, atol=1e-4):
        return bool(torch.allclose(torch.as_tensor(float(a)),
                                   torch.as_tensor(float(b)),
                                   rtol=rtol, atol=atol))


    # ════════════════════════════════════════════════════════════════════════
    #  Tiny synthetic instance (duplicate entries on purpose -> coalesce path)
    # ════════════════════════════════════════════════════════════════════════

    def make_instance(seed=0, xmax=7, ymax=6,
                      widths=(1, 3, 2, 1, 4, 2, 3, 1, 2, 2)):
        rng = np.random.RandomState(seed)
        p_index = [0]
        for w in widths:
            p_index.append(p_index[-1] + w)
        n = p_index[-1]
        Eh, Ev, G = xmax * (ymax - 1), (xmax - 1) * ymax, xmax * ymax

        def rand_sparse(R, max_per=4):
            rows, cols, vals = [], [], []
            for c in range(n):
                k = rng.randint(1, max_per + 1)
                r = rng.randint(0, R, size=k)            # duplicates possible
                rows += list(r)
                cols += [c] * k
                vals += [1.0] * k
            return torch.sparse_coo_tensor(
                torch.tensor([rows, cols], dtype=torch.long),
                torch.tensor(vals, dtype=torch.float32), (R, n))

        hor_coo, ver_coo, via_coo = (rand_sparse(Eh), rand_sparse(Ev),
                                     rand_sparse(G, 3))
        via_count = torch.tensor(rng.randint(0, 5, size=n), dtype=torch.float32)
        wl = torch.tensor(rng.uniform(1, 10, size=n), dtype=torch.float32)
        hor_cap2d = torch.tensor(rng.uniform(1.0, 4.0, (xmax, ymax - 1)),
                                 dtype=torch.float32)
        ver_cap2d = torch.tensor(rng.uniform(1.0, 4.0, (xmax - 1, ymax)),
                                 dtype=torch.float32)
        hor_pin = torch.tensor(rng.uniform(0, 0.5, (xmax, ymax)),
                               dtype=torch.float32)
        ver_pin = torch.tensor(rng.uniform(0, 0.5, (xmax, ymax)),
                               dtype=torch.float32)
        hor_el = torch.tensor(rng.uniform(0.5, 2.0, (1, ymax - 1)),
                              dtype=torch.float32)
        ver_el = torch.tensor(rng.uniform(0.5, 2.0, (xmax - 1, 1)),
                              dtype=torch.float32)
        m2_pitch, min_ulsc, via_layer = 0.25, 1.3, 4.5

        full = FullProblem(
            xmax=xmax, ymax=ymax,
            hor=ColMatrix.from_coo(hor_coo), ver=ColMatrix.from_coo(ver_coo),
            via=ColMatrix.from_coo(via_coo),
            wire_length=wl, via_count=via_count,
            p_index=torch.tensor(p_index, dtype=torch.long),
            hor_cap=hor_cap2d.flatten(), ver_cap=ver_cap2d.flatten(),
            w_h=hor_el.repeat(xmax, 1).flatten() * min_ulsc,
            w_v=ver_el.repeat(1, ymax).flatten() * min_ulsc,
            hor_pin_demand=hor_pin, ver_pin_demand=ver_pin,
            via_layer=via_layer, m2_pitch=m2_pitch,
            act="sigmoid", act_scale=0.5, device="cpu")
        raw = dict(hor_coo=hor_coo, ver_coo=ver_coo, via_coo=via_coo,
                   hor_cap2d=hor_cap2d, ver_cap2d=ver_cap2d,
                   hor_el=hor_el, ver_el=ver_el, hor_pin=hor_pin,
                   ver_pin=ver_pin, wl=wl, via_count=via_count,
                   m2_pitch=m2_pitch, min_ulsc=min_ulsc, via_layer=via_layer,
                   p_index=p_index)
        return full, raw


    def rand_dist(full, seed=1):
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(full.n, generator=g)
        return z, seg_softmax(z, full.seg, full.S)


    # ════════════════════════════════════════════════════════════════════════
    print("== T1: SpMV forward/backward parity vs torch.matmul(COO) ==")
    full, raw = make_instance()
    z, p = rand_dist(full)
    for name, coo, M in (("hor", raw["hor_coo"], full.hor),
                         ("ver", raw["ver_coo"], full.ver),
                         ("via", raw["via_coo"], full.via)):
        p1 = p.clone().requires_grad_(True)
        p2 = p.clone().requires_grad_(True)
        y1 = torch.matmul(coo.coalesce(), p1)
        y2 = M.to_spmv()(p2)
        w = torch.randn(y1.shape[0], generator=torch.Generator().manual_seed(7))
        (y1 * w).sum().backward()
        (y2 * w).sum().backward()
        check(f"{name} forward", torch.allclose(y1, y2, rtol=1e-5, atol=1e-5))
        check(f"{name} backward", torch.allclose(p1.grad, p2.grad,
                                                 rtol=1e-5, atol=1e-5))

    # ════════════════════════════════════════════════════════════════════════
    print("== T2: fast objective == model.objective_function ==")
    import model as dgr_model                                  # read-only


    class _RR:
        pass


    rr = _RR()
    rr.xmax, rr.ymax = full.xmax, full.ymax
    rr.cap_mat = [raw["hor_cap2d"], raw["ver_cap2d"]]
    shim = SimpleNamespace(use_ilp_metric=False, add_via=True,
                           via_layer=raw["via_layer"], act="sigmoid",
                           act_scale=0.5, celu_alpha=2.0)
    of_r, via_r, wl_r, mo_r, _, _ = dgr_model.objective_function(
        rr, raw["hor_coo"], raw["ver_coo"], raw["wl"],
        (raw["via_coo"], raw["via_count"]), p, shim,
        raw["hor_pin"], raw["ver_pin"], raw["hor_el"], raw["ver_el"],
        raw["min_ulsc"], raw["m2_pitch"])
    of_f, via_f, wl_f, mo_f = full.objective_full(p, want_max_overflow=True)
    check("overflow_cost equal", close(of_f, of_r))
    check("via_cost equal", close(via_f, via_r))
    check("wl_cost equal", close(wl_f, wl_r))
    check("max_overflow equal", close(mo_f, mo_r))

    # ════════════════════════════════════════════════════════════════════════
    print("== T3: fold-at-start exactness (values + gradients) ==")
    OFC, WLC, VIAC = 1.0, 0.5, 4.0
    g = torch.Generator().manual_seed(3)
    z0 = torch.randn(full.n, generator=g)

    # full path
    zf = z0.clone().requires_grad_(True)
    pf = seg_softmax(zf - zf.max(), full.seg, full.S)
    of1, via1, wl1, _ = full.objective_full(pf)
    loss1 = of1 * OFC + wl1 * WLC + via1 * VIAC
    loss1.backward()

    # active path (width-1 folded)
    ap = ActiveProblem(full, z0)
    check("width-1 subnets folded",
          int((ap.frozen_choice >= 0).sum()) == 3)            # widths has 3 ones
    pa = ap.probabilities(1.0, gumbel=False)
    of2, via2, wl2, _ = ap.objective(pa)                      # consts included
    loss2 = of2 * OFC + wl2 * WLC + via2 * VIAC
    loss2.backward()
    check("objective value equal after fold", close(loss1, loss2, rtol=1e-4))
    check("via component equal", close(via1, via2, rtol=1e-4))
    check("wl component equal", close(wl1, wl2, rtol=1e-4))
    check("gradients equal on active slice",
          torch.allclose(zf.grad[ap.cand_id], ap.logits.grad,
                         rtol=1e-3, atol=1e-5))

    # ════════════════════════════════════════════════════════════════════════
    print("== T4: prune == sending dropped logits to -inf ==")
    zp = z0.clone()
    # drop the lowest-prob candidate of every subnet with width >= 3
    drop = []
    pi = raw["p_index"]
    for s in range(len(pi) - 1):
        lo, hi = pi[s], pi[s + 1]
        if hi - lo >= 3:
            drop.append(lo + int(torch.argmin(zp[lo:hi])))
    keep_mask = torch.ones(full.n, dtype=torch.bool)
    keep_mask[drop] = False
    z_inf = zp.clone()
    z_inf[~keep_mask] = -60.0
    p_ref = seg_softmax(z_inf - z_inf.max(), full.seg, full.S)
    of3, via3, wl3, _ = full.objective_full(p_ref)

    keep_idx = keep_mask.nonzero(as_tuple=True)[0]
    hor_k = full.hor.slice_cols(keep_idx)
    ver_k = full.ver.slice_cols(keep_idx)
    via_k = full.via.slice_cols(keep_idx)
    gseg = full.seg[keep_idx]
    _, seg_k = torch.unique_consecutive(gseg, return_inverse=True)
    pk = seg_softmax(zp[keep_idx] - zp[keep_idx].max(), seg_k,
                     int(gseg.unique().numel()))
    d_h = hor_k.to_spmv()(pk)
    d_v = ver_k.to_spmv()(pk)
    V = via_k.to_spmv()(pk).view(full.xmax, full.ymax)
    ah, av = full.via_add(V)
    of4 = (full.w_h * torch.sigmoid((d_h + ah - full.hor_cap) * 0.5)).sum() \
        + (full.w_v * torch.sigmoid((d_v + av - full.ver_cap) * 0.5)).sum()
    via4 = (full.via_count[keep_idx] * pk).sum() * full.via_layer
    wl4 = (full.wire_length[keep_idx] * pk).sum() / full.m2_pitch
    check("pruned overflow equal", close(of3, of4, rtol=1e-4))
    check("pruned via equal", close(via3, via4, rtol=1e-4))
    check("pruned wl equal", close(wl3, wl4, rtol=1e-4))

    # ════════════════════════════════════════════════════════════════════════
    print("== T5: shrink(): freeze + prune bookkeeping stays exact ==")
    z_sharp = torch.zeros(full.n)
    pi_t = full.p_index
    for s in range(full.S):                       # make subnets 4,5 near-one-hot
        lo, hi = int(pi_t[s]), int(pi_t[s + 1])
        if s in (4, 5) and hi - lo > 1:
            z_sharp[lo] = 12.0
    ap2 = ActiveProblem(full, z_sharp)
    n_active0, S_active0 = ap2.n_a, ap2.S_a
    ap2.shrink(freeze_thresh=0.995, prune_eps=0.0)            # pass 1: stability
    st = ap2.shrink(freeze_thresh=0.995, prune_eps=0.0)       # pass 2: freezes
    check("freeze happened", st["rebuilt"] and st["frozen"] >= 2)
    p_full_re = ap2.expand_full()
    sums = torch.zeros(full.S).scatter_add_(0, full.seg, p_full_re)
    check("expand_full sums to 1 per subnet",
          torch.allclose(sums, torch.ones(full.S), atol=1e-5))
    ofA, viaA, wlA, _ = full.objective_full(p_full_re)
    pa2 = ap2.probabilities(1.0, gumbel=False)
    ofB, viaB, wlB, _ = ap2.objective(pa2)
    check("post-shrink objective equals full at expanded point",
          close(ofA * OFC + wlA * WLC + viaA * VIAC,
                ofB * OFC + wlB * WLC + viaB * VIAC, rtol=1e-4))

    # optimizer-state carry across a rebuild
    ap3 = ActiveProblem(full, z0)
    opt = make_optimizer("rmsprop", [ap3.logits], lr=0.5)
    for _ in range(3):
        p3 = ap3.probabilities(1.0, gumbel=False)
        of_, via_, wl_, _ = ap3.objective(p3, include_consts=False)
        loss = of_ + wl_ * WLC + via_ * VIAC
        opt.zero_grad()
        loss.backward()
        opt.step()
    old_param = ap3.logits
    old_sq = opt.state[old_param]["square_avg"].clone()
    ap3.shrink(freeze_thresh=2.0, prune_eps=0.4)              # prune-only
    if ap3.n_a < n_active0:
        from fastdgr_core import carry_optimizer_state
        new_opt = make_optimizer("rmsprop", [ap3.logits], lr=0.5)
        carry_optimizer_state(opt, old_param, new_opt, ap3.logits,
                              ap3._last_keep_local)
        sq = new_opt.state[ap3.logits]["square_avg"]
        check("optimizer state carried (sliced)",
              torch.allclose(sq, old_sq[ap3._last_keep_local]))
    else:
        check("optimizer state carried (sliced)", False)

    # ════════════════════════════════════════════════════════════════════════
    print("== T6: discrete scorer vs dense brute force ==")
    g6 = torch.Generator().manual_seed(6)
    sel = torch.zeros(full.S, dtype=torch.long)
    for s in range(full.S):
        lo, hi = int(pi_t[s]), int(pi_t[s + 1])
        sel[s] = lo + int(torch.randint(0, hi - lo, (1,), generator=g6))
    stt = build_state(full, sel)
    H = raw["hor_coo"].to_dense()
    Vr = raw["ver_coo"].to_dense()
    Gd = raw["via_coo"].to_dense()
    D_h_bf = H[:, sel].sum(1)
    D_v_bf = Vr[:, sel].sum(1)
    V_bf = Gd[:, sel].sum(1).view(full.xmax, full.ymax)
    ah, av = full.via_add(V_bf)
    check("tot_h matches brute force",
          torch.allclose(stt.tot_h, D_h_bf + ah, atol=1e-4))
    check("tot_v matches brute force",
          torch.allclose(stt.tot_v, D_v_bf + av, atol=1e-4))
    sc = score_state(full, stt, 1.0, WLC, VIAC)
    of_bf = (full.w_h * torch.relu(D_h_bf + ah - full.hor_cap)).sum() \
        + (full.w_v * torch.relu(D_v_bf + av - full.ver_cap)).sum()
    tot_bf = float(of_bf + WLC * raw["wl"][sel].sum() / full.m2_pitch
                   + VIAC * raw["via_count"][sel].sum() * full.via_layer)
    check("score matches brute force", close(sc["total"], tot_bf, rtol=1e-4))

    # ════════════════════════════════════════════════════════════════════════
    print("== T7: best-of-K rounding never worse than argmax ==")
    _, p_soft = rand_dist(full, seed=11)
    sel_bk, sc_bk, all_sc = best_of_k_rounding(full, p_soft, k=8,
                                               of_coeff=1.0, wl_coeff=WLC,
                                               via_coeff=VIAC,
                                               generator=torch.Generator()
                                               .manual_seed(2))
    check("K samples scored", len(all_sc) == 8)
    check("best <= argmax sample", sc_bk["total"] <= all_sc[0]["total"] + 1e-6)

    print("== T8: refinement is monotone, audited, fixes engineered overflow ==")
    sel_r, sc_r, rst = refine(full, sel_bk, of_coeff=1.0, wl_coeff=WLC,
                              via_coeff=VIAC, passes=3, max_moves=500,
                              audit=True, log=None)
    check("refine monotone",
          sc_r["total"] <= rst["score_before"]["total"] + 1e-6)

    # engineered: 2 subnets x 2 candidates share hor edge 0 (cap 1)
    xm, ym = 2, 3
    hor_e = torch.sparse_coo_tensor(torch.tensor([[0, 1, 0, 1],
                                                  [0, 1, 2, 3]]),
                                    torch.ones(4), (xm * (ym - 1), 4))
    ver_e = torch.sparse_coo_tensor(torch.zeros(2, 0, dtype=torch.long),
                                    torch.zeros(0), ((xm - 1) * ym, 4))
    via_e = torch.sparse_coo_tensor(torch.zeros(2, 0, dtype=torch.long),
                                    torch.zeros(0), (xm * ym, 4))
    fe = FullProblem(
        xmax=xm, ymax=ym, hor=ColMatrix.from_coo(hor_e),
        ver=ColMatrix.from_coo(ver_e), via=ColMatrix.from_coo(via_e),
        wire_length=torch.tensor([1.0, 1.2, 1.0, 1.2]),
        via_count=torch.zeros(4),
        p_index=torch.tensor([0, 2, 4]),
        hor_cap=torch.tensor([1.0, 10.0, 10.0, 10.0]),
        ver_cap=torch.full(((xm - 1) * ym,), 10.0),
        w_h=torch.ones(xm * (ym - 1)), w_v=torch.ones((xm - 1) * ym),
        hor_pin_demand=torch.zeros(xm, ym), ver_pin_demand=torch.zeros(xm, ym),
        via_layer=1.0, m2_pitch=1.0, device="cpu")
    sel_e = torch.tensor([0, 2])                       # both through edge 0
    sel_e2, sc_e2, _ = refine(fe, sel_e, of_coeff=1.0, wl_coeff=0.5,
                              via_coeff=4.0, passes=3, max_moves=10,
                              audit=True, log=None)
    check("engineered overflow removed", sc_e2["overflow_units"] == 0.0)
    check("exactly one subnet moved",
          int((sel_e2 != torch.tensor([0, 2])).sum()) == 1)

    print("== T9: guide distributions ==")
    p_onehot = selection_to_distribution(full, sel_r)
    sums = torch.zeros(full.S).scatter_add_(0, full.seg, p_onehot)
    check("onehot sums to 1", torch.allclose(sums, torch.ones(full.S)))
    p_blend = blend_distribution(full, p_soft, sel_r, beta=0.6)
    sums = torch.zeros(full.S).scatter_add_(0, full.seg, p_blend)
    check("blend sums to 1", torch.allclose(sums, torch.ones(full.S),
                                            atol=1e-5))
    from fastdgr_core import seg_max
    _, arg_b = seg_max(p_blend, full.seg, full.S)
    check("blend argmax == refined selection", torch.equal(arg_b, sel_r))

    # ════════════════════════════════════════════════════════════════════════
    print("== T10: synthetic-v2 capacity transforms ==")
    from generate_synthetic_v2 import (randomize_capacity, t_blockage,
                                       t_flatten, t_scale, t_smooth)

    rngA = np.random.RandomState(42)
    layers = [torch.rand(12, 11) * 3 + 1 for _ in range(3)]
    orig = [l.clone() for l in layers]
    out, prm = t_smooth([l.clone() for l in layers], rngA)
    check("smooth keeps shapes", all(o.shape == l.shape
                                     for o, l in zip(out, layers)))
    check("smooth bounded", all(float((o / l).max()) < 1.0 + prm["amp"] + 1e-4
                                for o, l in zip(out, layers)))
    out, prm = t_flatten([l.clone() for l in layers], rngA)
    check("flatten reduces std", all(o.std() <= l.std() + 1e-6
                                     for o, l in zip(out, layers)))
    out, prm = t_blockage([l.clone() for l in layers],
                          np.random.RandomState(1))
    check("blockage reduces total cap", sum(float(o.sum()) for o in out)
          < sum(float(l.sum()) for l in layers))
    out, prm = t_scale([l.clone() for l in layers], np.random.RandomState(2))
    check("scale is uniform", close(out[0].sum() / layers[0].sum(),
                                    prm["gamma"], rtol=1e-5))

    # real templates store cap_mat_3D as a TUPLE of layer lists — mirror that
    var = {"region3D": SimpleNamespace(
        cap_mat_3D=([l.clone() for l in layers],
                    [torch.rand(11, 12) * 3 + 1 for _ in range(2)]))}
    ap1 = randomize_capacity(var, np.random.RandomState(5),
                             ["smooth", "blockage", "flatten", "scale"],
                             p_identity=0.0)
    check("randomize_capacity applied >=1 transform", len(ap1) >= 1)
    check("capacities non-negative",
          all(float(t.min()) >= 0 for d in (0, 1)
              for t in var["region3D"].cap_mat_3D[d]))
    var2a = {"region3D": SimpleNamespace(
        cap_mat_3D=([l.clone() for l in orig], [orig[0].T.clone()]))}
    var2b = {"region3D": SimpleNamespace(
        cap_mat_3D=([l.clone() for l in orig], [orig[0].T.clone()]))}
    randomize_capacity(var2a, np.random.RandomState(9), ["smooth"], 0.0)
    randomize_capacity(var2b, np.random.RandomState(9), ["smooth"], 0.0)
    check("transforms deterministic per seed",
          all(torch.allclose(a, b) for a, b in
              zip(var2a["region3D"].cap_mat_3D[0],
                  var2b["region3D"].cap_mat_3D[0])))
    var3 = {"region3D": SimpleNamespace(cap_mat_3D=([orig[0].clone()],
                                                    [orig[0].T.clone()]))}
    ap3_ = randomize_capacity(var3, np.random.RandomState(3), ["smooth"],
                              p_identity=1.0)
    check("p_identity=1 is a no-op", len(ap3_) == 0
          and torch.allclose(var3["region3D"].cap_mat_3D[0][0], orig[0]))

    # ════════════════════════════════════════════════════════════════════════
    print("== T11: warm-start loader key handling ==")
    from dgr_fast import load_warmstart

    with tempfile.TemporaryDirectory() as td:
        zsrc = torch.randn(full.n).numpy().astype(np.float32)
        for key in ("logits", "best_logits", "probabilities"):
            f = os.path.join(td, f"{key}.npz")
            if key == "probabilities":
                np.savez(f, probabilities=seg_softmax(
                    torch.tensor(zsrc), full.seg, full.S).numpy())
            else:
                np.savez(f, **{key: zsrc})
            z = load_warmstart(f, full)
            check(f"{key} accepted", z is not None and z.shape[0] == full.n)
            if z is not None:
                m = torch.zeros(full.S).scatter_add_(0, full.seg, z)
                w = (full.p_index[1:] - full.p_index[:-1]).float()
                check(f"{key} per-subnet centered",
                      float((m / w).abs().max()) < 1e-4)
                check(f"{key} clamped", float(z.abs().max()) <= 5.0)
        f = os.path.join(td, "junk.npz")
        np.savez(f, junk=zsrc)
        check("unusable key skipped", load_warmstart(f, full) is None)
        f = os.path.join(td, "shape.npz")
        np.savez(f, logits=zsrc[:-3])
        check("shape mismatch skipped", load_warmstart(f, full) is None)

    # ════════════════════════════════════════════════════════════════════════
    print("== T12: mini end-to-end optimize -> round -> refine ==")
    from dgr_fast import optimize

    mini_args = SimpleNamespace(
        iter=120, t=1.0, use_gumble=True, overflow_coeff=1.0, wl_coeff=0.5,
        via_coeff=4.0, optimizer="rmsprop", lr=0.5, weight_decay=0.0, beta1=0.9,
        check_every=25, freeze_thresh=0.995, prune_eps=0.02, patience=999,
        min_iter=10, rel_tol=1e-4, seed=0)
    z_init = torch.randn(full.n, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        p0 = seg_softmax(z_init, full.seg, full.S)
        of0, via0, wl0, _ = full.objective_full(p0)
        tot0 = float(of0 + 0.5 * wl0 + 4.0 * via0)
    ap_f, fin, iters, opt_s, slog = optimize(full, z_init, mini_args)
    check("optimizer ran", iters > 0)
    check("final <= initial", fin["total"] <= tot0 + 1e-3)
    pf = ap_f.expand_full()
    sums = torch.zeros(full.S).scatter_add_(0, full.seg, pf)
    check("final distribution valid", torch.allclose(sums, torch.ones(full.S),
                                                     atol=1e-5))
    sel_f, sc_f, _ = best_of_k_rounding(full, pf, k=8, of_coeff=1.0,
                                        wl_coeff=0.5, via_coeff=4.0)
    sel_f, sc_f2, _ = refine(full, sel_f, 1.0, 0.5, 4.0, passes=2,
                             max_moves=200, audit=True, log=None)
    check("pipeline discrete output valid",
          bool((sel_f >= full.p_index[:-1]).all()
               and (sel_f < full.p_index[1:]).all()))

    # ════════════════════════════════════════════════════════════════════════
    print("== T13: guide_writer parity + mode invariants ==")
    from guide_writer import write_guide_mode, critical_nets
    import util as dgr_util


    def _mock_pool(full):
        """nets / candidate_pool / p2pat shaped like data.process_pool output:
    subnet s -> (net s, tree 0, pin 1, cand j); 1 distinct via per cand."""
        nets, pool, rows = [], [], []
        pi = full.p_index
        for s in range(full.S):
            nets.append(SimpleNamespace(net_name=f"n{s}", net_ID=s))
            cands = []
            for j in range(int(pi[s + 1] - pi[s])):
                cands.append((0.0, np.array([[s], [j]], dtype=np.int64)))
                rows.append((s, 0, 1, j))
            pool.append([[([], []), ([], cands)]])     # [net][tree][pin][1]=cands
        return nets, pool, np.array(rows)


    def _parse_guide(path):
        blocks, key = set(), None
        vias = []
        with open(path) as fh:
            for ln in fh:
                t = ln.split()
                if len(t) == 3:
                    if key is not None:
                        blocks.add((key, tuple(vias)))
                    key, vias = (t[0], t[1], t[2]), []
                elif len(t) == 2:
                    vias.append((t[0], t[1]))
        if key is not None:
            blocks.add((key, tuple(vias)))
        return blocks


    nets_m, pool_m, p2pat_m = _mock_pool(full)
    os.makedirs("./CUGR2_guide", exist_ok=True)
    _, p13 = rand_dist(full, seed=13)
    dgr_util.write_CUGR_input(nets_m, p13.clone(), full.seg, pool_m,
                              p2pat_m.copy(), "TESTKIT_util", 1.0)
    st13 = write_guide_mode("./CUGR2_guide/CUgr_TESTKIT_new.txt", nets_m, pool_m,
                            p2pat_m, full, p13, sel_r, mode="threshold",
                            select_threshold=1.0)
    A = _parse_guide("./CUGR2_guide/CUgr_TESTKIT_util.txt")
    B = _parse_guide("./CUGR2_guide/CUgr_TESTKIT_new.txt")
    check("threshold mode parse-equivalent to util.write_CUGR_input", A == B)

    st_k1 = write_guide_mode("./CUGR2_guide/CUgr_TESTKIT_k1.txt", nets_m, pool_m,
                             p2pat_m, full, p13, sel_r, mode="k1")
    check("k1 writes exactly 1 path per net", st_k1["max_paths_per_net"] == 1
          and st_k1["paths_written"] == full.S)
    st_d2 = write_guide_mode("./CUGR2_guide/CUgr_TESTKIT_d2.txt", nets_m, pool_m,
                             p2pat_m, full, p13, sel_r, mode="diverse2")
    check("diverse2 writes <=2, includes the pick",
          st_d2["max_paths_per_net"] <= 2 and st_d2["paths_written"] >= full.S)
    D2 = _parse_guide("./CUGR2_guide/CUgr_TESTKIT_d2.txt")
    K1 = _parse_guide("./CUGR2_guide/CUgr_TESTKIT_k1.txt")
    check("diverse2 superset of k1", K1.issubset(D2))

    st_cr = write_guide_mode("./CUGR2_guide/CUgr_TESTKIT_cr.txt", nets_m, pool_m,
                             p2pat_m, full, p13, sel_r, mode="criticality",
                             state=build_state(full, sel_r))
    check("criticality reports critical nets", "critical_nets" in st_cr)
    crit = critical_nets(full, build_state(full, sel_r), p2pat_m)
    n_crit_paths = sum(1 for (k, v) in _parse_guide(
        "./CUGR2_guide/CUgr_TESTKIT_cr.txt") if int(k[1]) in crit)
    check("critical nets get exactly 1 path each",
          n_crit_paths == len([s for s in range(full.S)
                               if int(p2pat_m[int(full.p_index[s])][0]) in crit]))
    for f in ("util", "new", "k1", "d2", "cr"):
        try:
            os.remove(f"./CUGR2_guide/CUgr_TESTKIT_{f}.txt")
        except OSError:
            pass

    # ════════════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
