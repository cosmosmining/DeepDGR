#!/usr/bin/env python3
"""ispd1819_gropt.py — GR-only differentiable layer assignment for ISPD'18/19 (the new flow's optimizer there).

dtla.py / dtla_via.py (DGR's idea applied to layer assignment: a softmax over the legal layers of every straight
run, expected wire demand on every edge, expected vias at every junction from the runs' layer CDFs, annealed Adam,
argmax rounding with keep-best) need STA paths, power activity and the ISPD'25 exponential overflow. ISPD'18/19
has no timing or power data, so this is the GR-only variant on the metric DGR (DAC'24, Table 2) reports, computed
the way CUGR2 computes it (ispd1819_to_igr.metrics):

    score = 500 * overflow + 4 * vias + 0.5 * wirelength          (DGR's ICCAD'19 weights)
    overflow = sum over edges of max(0, #wires - capacity)          (wires only, as CUGR2's printStatistics)
    vias     = sum over junctions of (max - min) of the layers there (incl. the pin layer)

Layer assignment leaves the 2-D wirelength unchanged, so the relaxed objective is
    J(p) = 500 * sum_e softplus_b(U_e(p) - c_e) / b  +  4 * sum_v E[#vias at v](p)
with U_e(p) = background wires + sum_{runs r over e} p_r(layer of e), and
    E[#vias at v] = sum_z P(min_v <= z < max_v) = sum_z 1 - prod_r F_r(z) [pin <= z] - prod_r (1 - F_r(z)) [pin > z]
(F_r = layer CDF of run r; exact for independent softmaxes, as in dtla.py). Each rounding is scored exactly and the
best one (the start counts) is written, so a round never gets worse; the driver (slurm/ispd1819_gr.sh) keeps a
round only if the full-route CUGR2 score improves. Decomposition into runs reuses route_export.segments_to_polys /
tree_connects read-only; a net whose decomposition would add vias or wirelength is left untouched.
No GNN warm start: the D2 layer-assignment GNN's inputs are STA slack / criticality and power activity, which do
not exist for ISPD'18/19 (a GR-objective GNN needs its own training).

  python ispd1819_gropt.py --model D --route in.route --out out.route [--max_nets N --steps S --json J]
  python ispd1819_gropt.py --self_test
"""
import argparse
import json
import os
import sys
import tempfile
import time
from collections import defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import ispd1819_to_igr as IG                                 # NEW sibling
import route_export as RE                                    # READ-ONLY reuse

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))


def log(m):
    print(f"[gropt {time.strftime('%H:%M:%S')}] {m}", flush=True)


def read_route(path):
    return [(n, [IG.norm_seg(s) for s in segs]) for n, segs in IG.iter_route(path)]


def decompose(segs, pins, dirs, Hc, Vc, px, py):
    """-> (runs, (wl_dbu, vias) of the original net) or None. run = (d, fixed, lo, hi, cur_k, p0, p1)."""
    nodes = {(x, y): (lo, lo) for x, y, lo, hi in pins}
    wires = [s for s in segs if s[2] == s[5]]
    if not wires or len(nodes) <= 1:
        return None
    vias0 = sum(s[5] - s[2] for s in segs if s[2] != s[5])
    wl0 = sum((px[s[3]] - px[s[0]]) if s[1] == s[4] else (py[s[4]] - py[s[1]]) for s in wires)
    polys = RE.segments_to_polys(segs, nodes)
    if not polys or not RE.tree_connects(nodes, polys):
        return None
    cov = defaultdict(list)
    for xl, yl, z, xh, yh, _ in wires:
        if z < 1:
            return None
        cov[(z, yl) if dirs[z] == 0 else (z, xl)].append((xl, xh) if dirs[z] == 0 else (yl, yh))
    runs = []
    for pts in polys:
        (x0, y0), (x1, y1) = pts[0], pts[-1]
        d = 0 if y0 == y1 else 1
        fixed = y0 if d == 0 else x0
        lo, hi = (min(x0, x1), max(x0, x1)) if d == 0 else (min(y0, y1), max(y0, y1))
        cur = None
        for k, z in enumerate(Hc if d == 0 else Vc):
            if any(a <= lo and hi <= b for a, b in cov.get((z, fixed), ())):
                cur = k
                break
        if cur is None:
            return None
        runs.append((d, fixed, lo, hi, cur, (x0, y0), (x1, y1)))
    return runs, (int(wl0), int(vias0))


def rebuild(runs, layers, pin_lo):
    wires, span = [], defaultdict(list)
    for (d, fixed, lo, hi, _, p0, p1), z in zip(runs, layers):
        wires.append((lo, fixed, z, hi, fixed, z) if d == 0 else (fixed, lo, z, fixed, hi, z))
        span[p0].append(z)
        span[p1].append(z)
    for p, lo in pin_lo.items():
        span[p].append(lo)
    vias = []
    for (x, y), zs in span.items():
        a, b = min(zs), max(zs)
        if b > a:
            vias.append((x, y, a, x, y, b))
    return wires + vias


def optimize(M, nets, max_nets=300000, steps=150, lr=0.1, strength=4.0, beta=4.0, check_every=10,
             t0=1.0, t_end=0.1):
    L, X, Y = M["L"], M["X"], M["Y"]
    dirs = M["dirs"]
    Hc = [z for z in range(1, L) if dirs[z] == 0]
    Vc = [z for z in range(1, L) if dirs[z] == 1]
    K = max(len(Hc), len(Vc))
    px, py = M["px"], M["py"]
    pins = {nm: p for _, nm, _, p in M["nets"]}
    cap = np.maximum(M["cap"], 0.0)
    # full wire usage and per-net hotness (sum over its wire edges of max(0, usage - cap + 1))
    U = IG.Usage(M)
    for _, segs in nets:
        for s in segs:
            U.add(s)
    Ufull = U.usage()
    slack1 = np.maximum(Ufull - cap + 1.0, 0.0)
    rows = []
    for i, (_, segs) in enumerate(nets):
        for xl, yl, zl, xh, yh, zh in segs:
            if zl == zh and zl >= 1:
                rows.append((i, zl, xl, yl, xh, yh))
    a = np.array(rows, dtype=np.int64).reshape(-1, 6)
    hot = np.zeros(len(nets))
    if len(a):
        ln = np.maximum(a[:, 4] - a[:, 2], a[:, 5] - a[:, 3])
        rep = np.repeat(np.arange(len(a)), ln)
        off = np.arange(len(rep)) - np.repeat(np.cumsum(ln) - ln, ln)
        hz = a[rep, 4] > a[rep, 2]
        xs = np.where(hz, a[rep, 2] + off, a[rep, 2])
        ys = np.where(hz, a[rep, 3], a[rep, 3] + off)
        hot = np.bincount(a[rep, 0], weights=slack1[a[rep, 1], xs, ys], minlength=len(nets))
    nvias = np.array([sum(s[5] - s[2] for s in segs if s[2] != s[5]) for _, segs in nets])
    order = np.lexsort((-nvias, -hot))                       # hottest first, then via-heavy
    t1 = time.time()
    sel, R = [], []
    stats = dict(nets=len(nets), hot_nets=int((hot > 0).sum()), tried=0, frozen=0)
    for i in order[:max_nets]:
        name, segs = nets[i]
        stats["tried"] += 1
        pp = pins.get(name, [])
        dec = decompose(segs, pp, dirs, Hc, Vc, px, py)
        if dec is None:
            stats["frozen"] += 1
            continue
        runs, (wl0, v0) = dec
        pin_lo = {(x, y): lo for x, y, lo, hi in pp}
        cur_layers = [(Hc if r[0] == 0 else Vc)[r[4]] for r in runs]
        rb = rebuild(runs, cur_layers, pin_lo)
        wl1 = sum((px[s[3]] - px[s[0]]) if s[1] == s[4] else (py[s[4]] - py[s[1]]) for s in rb if s[2] == s[5])
        v1 = sum(s[5] - s[2] for s in rb if s[2] != s[5])
        if wl1 > wl0 or v1 > v0:
            stats["frozen"] += 1
            continue
        sel.append((i, runs, pin_lo))
    log(f"selected {len(sel)} nets ({stats['frozen']} frozen of {stats['tried']} tried; {stats['hot_nets']} hot) "
        f"in {time.time() - t1:.0f}s")
    if not sel:
        return {}, stats
    # background = full usage minus the selected nets' original wires
    Us = IG.Usage(M)
    for i, _, _ in sel:
        for s in nets[i][1]:
            Us.add(s)
    Ubg = (Ufull - Us.usage()).astype(np.float64)
    # runs, candidate layers, edge incidences
    rd, rf, rlo, rhi, rcur, CL = [], [], [], [], [], []
    pt_id, pv_p, pv_r, pt_pin = {}, [], [], []
    run_of_net = []
    for j, (i, runs, pin_lo) in enumerate(sel):
        first = len(rd)
        for d, fixed, lo, hi, cur, p0, p1 in runs:
            r = len(rd)
            cands = Hc if d == 0 else Vc
            rd.append(d); rf.append(fixed); rlo.append(lo); rhi.append(hi); rcur.append(cur)
            CL.append(cands + [-1] * (K - len(cands)))
            for p in (p0, p1):
                key = (j, p)
                if key not in pt_id:
                    pt_id[key] = len(pt_pin)
                    pt_pin.append(pin_lo.get(p, -1))
                pv_p.append(pt_id[key]); pv_r.append(r)
        for p, lo in pin_lo.items():                    # pin G-cells that are not run ends (cannot happen
            if (j, p) not in pt_id:                     # after tree_connects, kept for safety)
                pt_id[(j, p)] = len(pt_pin)
                pt_pin.append(lo)
        run_of_net.append((first, len(rd)))
    rd, rf, rlo, rhi, rcur = map(lambda v: np.array(v, dtype=np.int64), (rd, rf, rlo, rhi, rcur))
    CL = np.array(CL, dtype=np.int64)
    Rn = len(rd)
    ln = rhi - rlo
    inc_r = np.repeat(np.arange(Rn), ln)
    off = np.arange(len(inc_r)) - np.repeat(np.cumsum(ln) - ln, ln)
    ex = np.where(rd[inc_r] == 0, rlo[inc_r] + off, rf[inc_r])
    ey = np.where(rd[inc_r] == 0, rf[inc_r], rlo[inc_r] + off)
    f = np.where(CL[inc_r] >= 0, CL[inc_r] * (X * Y) + (ex * Y + ey)[:, None], 0)
    T, inv = np.unique(f.ravel(), return_inverse=True)
    inv = inv.reshape(f.shape)
    capT = cap.ravel()[T]
    UbgT = Ubg.ravel()[T]
    valid = CL >= 0
    pv_p = np.array(pv_p, dtype=np.int64)
    pv_r = np.array(pv_r, dtype=np.int64)
    pin = np.array(pt_pin, dtype=np.int64)
    P = len(pin)
    log(f"problem: {Rn} runs, {len(inc_r)} edge incidences x {K} layers, {len(T)} edge-layer cells, {P} junctions")

    def exact(choice):
        lay = CL[np.arange(Rn), choice]
        t_idx = inv[np.arange(len(inc_r)), choice[inc_r]]
        uT = UbgT + np.bincount(t_idx, minlength=len(T))
        ofT = float(np.where((uT > 0) & (uT > capT), uT - capT, 0.0).sum())
        mn = np.where(pin >= 0, pin, 10 ** 6).astype(np.int64)
        mx = np.where(pin >= 0, pin, -1).astype(np.int64)
        np.minimum.at(mn, pv_p, lay[pv_r])
        np.maximum.at(mx, pv_p, lay[pv_r])
        ok = mx >= mn
        vias = int((mx - mn)[ok].sum())
        return IG.W_OF * ofT + IG.W_VIA * vias, ofT, vias

    # torch relaxation
    th = torch.zeros((Rn, K), dtype=torch.float32)
    th[torch.arange(Rn), torch.as_tensor(rcur)] = strength
    th[~torch.as_tensor(valid)] = -1e4
    th.requires_grad_(True)
    inc_r_t = torch.as_tensor(inc_r)
    inv_t = torch.as_tensor(inv)
    capT_t = torch.as_tensor(capT, dtype=torch.float32)
    UbgT_t = torch.as_tensor(UbgT, dtype=torch.float32)
    Lz = L
    leq = torch.as_tensor((CL[:, :, None] <= np.arange(Lz)[None, None, :]) & valid[:, :, None], dtype=torch.float32)
    pin_t = torch.as_tensor(pin)
    zz = torch.arange(Lz)[None, :]
    pin_le = torch.where(pin_t[:, None] >= 0, (pin_t[:, None] <= zz).float(), torch.ones(1))
    pin_gt = torch.where(pin_t[:, None] >= 0, (pin_t[:, None] > zz).float(), torch.ones(1))
    pv_p_t, pv_r_t = torch.as_tensor(pv_p), torch.as_tensor(pv_r)
    validf = torch.as_tensor(valid)

    def relaxed(tau):
        p = torch.softmax(th / tau, dim=1)
        uT = UbgT_t.index_add(0, inv_t.reshape(-1), p[inc_r_t].reshape(-1) * validf[inc_r_t].reshape(-1).float())
        of = torch.nn.functional.softplus(beta * (uT - capT_t)).sum() / beta
        F = torch.einsum("rk,rkz->rz", p, leq).clamp(1e-7, 1 - 1e-7)
        sle = torch.zeros((P, Lz)).index_add(0, pv_p_t, torch.log(F)[pv_r_t])
        sgt = torch.zeros((P, Lz)).index_add(0, pv_p_t, torch.log1p(-F)[pv_r_t])
        ev = (1.0 - torch.exp(sle) * pin_le - torch.exp(sgt) * pin_gt)[:, :Lz - 1].clamp_min(0).sum()
        return IG.W_OF * of + IG.W_VIA * ev, of, ev

    best_choice = rcur.copy()
    best = exact(best_choice)
    start = best
    log(f"start (rebuilt current layers): J={best[0]:.1f} of_T={best[1]:.2f} vias={best[2]}")
    opt = torch.optim.Adam([th], lr=lr)
    t2 = time.time()
    for k in range(steps):
        tau = t0 * (t_end / t0) ** (k / max(steps - 1, 1))
        opt.zero_grad()
        J, of, ev = relaxed(tau)
        J.backward()
        with torch.no_grad():
            th.grad[~validf] = 0
        opt.step()
        if (k + 1) % check_every == 0 or k == steps - 1:
            with torch.no_grad():
                ch = th.argmax(dim=1).numpy()
            e = exact(ch)
            if e[0] < best[0]:
                best, best_choice = e, ch.copy()
            if (k + 1) % (check_every * 5) == 0 or k == steps - 1:
                log(f"step {k + 1}: relaxed J={J.item():.1f} (of {of.item():.1f} ev {ev.item():.1f}) tau={tau:.3f} | "
                    f"rounded J={e[0]:.1f} of_T={e[1]:.2f} vias={e[2]} | best {best[0]:.1f}")
    stats.update(runs=int(Rn), incidences=int(len(inc_r)), junctions=int(P), steps=steps,
                 opt_s=round(time.time() - t2, 1), start_J=round(start[0], 2), start_of_T=round(start[1], 3),
                 start_vias=int(start[2]), best_J=round(best[0], 2), best_of_T=round(best[1], 3),
                 best_vias=int(best[2]), runs_moved=int((best_choice != rcur).sum()))
    new = {}
    lay = CL[np.arange(Rn), best_choice]
    for j, (i, runs, pin_lo) in enumerate(sel):
        a_, b_ = run_of_net[j]
        new[i] = rebuild(runs, [int(z) for z in lay[a_:b_]], pin_lo)
    return new, stats


def write_route(nets, new, path):
    with open(path + ".part", "w") as fh:
        for i, (name, segs) in enumerate(nets):
            fh.write(name + "\n(\n")
            for s in new.get(i, segs):
                fh.write("%d %d %d %d %d %d\n" % s)
            fh.write(")\n")
    os.replace(path + ".part", path)


def self_test():
    """Toy: one congested H edge on Metal3; a net's H run sits on it, Metal5 is free -> the optimizer moves it up
    (the stacks at both ends grow by 2 each: +4 vias = +16, overflow -1 = -500): the CUGR2 score drops by 484."""
    d = tempfile.mkdtemp(prefix="gropt_")
    IG._toy_dump(d)
    out = os.path.join(d, "model")
    IG.convert(d, os.path.join(d, "t.def"), os.path.join(d, "t.lef"), out, "toy")
    M = IG.load_model(out)
    M["cap"][:] = 0.0
    M["cap"][1:] = 5.0                                       # roomy everywhere ...
    M["cap"][2, 2, 1] = 0.0                                  # ... except Metal3 edge (2,1)-(3,1)
    # net n0 (pins (1,1) and (4,4), Metal1): H run on Metal3 y=1 x 1..4, V run on Metal2 x=4 y 1..4
    route = os.path.join(d, "in.route")
    with open(route, "w") as fh:
        fh.write("n0\n(\n1 1 0 1 1 2\n1 1 2 4 1 2\n4 1 1 4 1 2\n4 1 1 4 4 1\n4 4 0 4 4 1\n)\n")
        fh.write("n1\n(\n)\nn2\n(\n)\nn3\n(\n)\n")
    nets = read_route(route)
    s0 = IG.metrics(M, _usage(M, nets))
    new, st = optimize(M, nets, steps=60, check_every=5)
    write_route(nets, new, os.path.join(d, "out.route"))
    s1 = IG.metrics(M, _usage(M, read_route(os.path.join(d, "out.route"))))
    ok = s0["overflow"] == 1 and s1["overflow"] == 0 and s1["vias"] == s0["vias"] + 4 \
        and s1["wirelength"] == s0["wirelength"] and abs((s0["score_dgr"] - s1["score_dgr"]) - 484) < 1e-6
    print(f"  congested Metal3 edge: score {s0['score_dgr']} -> {s1['score_dgr']} (of {s0['overflow']}->{s1['overflow']}, "
          f"vias {s0['vias']}->{s1['vias']}, WL kept): {ok}")
    # no-op when nothing is congested: never worse, route connectivity kept
    M["cap"][2, 2, 1] = 5.0
    new2, st2 = optimize(M, nets, steps=30, check_every=5)
    write_route(nets, new2, os.path.join(d, "out2.route"))
    s2 = IG.metrics(M, _usage(M, read_route(os.path.join(d, "out2.route"))))
    ok2 = s2["score_dgr"] <= s0["score_dgr"] - 500 and s2["vias"] <= s0["vias"]
    print(f"  uncongested: score {s0['score_dgr'] - 500} -> {s2['score_dgr']} (never worse): {ok2}")
    ev = os.environ.get("ISPD24_EVALUATOR")
    ok3 = True
    if ev and os.path.exists(ev):
        e0 = IG.run_evaluator(ev, os.path.join(out, "toy.cap"), os.path.join(out, "toy.net"), route)
        e = IG.run_evaluator(ev, os.path.join(out, "toy.cap"), os.path.join(out, "toy.net"), os.path.join(d, "out.route"))
        ok3 = e.get("open_nets") == e0.get("open_nets") == 2 and not e["evaluator_assert"]   # n1, n3 left empty
        print(f"  official ISPD'24 evaluator: n0 stays connected after the move (opens {e0.get('open_nets')} -> "
              f"{e.get('open_nets')}, only the two empty toy nets): {ok3}")
    import shutil
    shutil.rmtree(d, ignore_errors=True)
    ok &= ok2 and ok3
    print("SELF-TEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def _usage(M, nets):
    U = IG.Usage(M)
    for _, segs in nets:
        for s in segs:
            U.add(s)
    return U


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--route")
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--max_nets", type=int, default=300000)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--self_test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    t0 = time.time()
    M = IG.load_model(a.model)
    nets = read_route(a.route)
    log(f"{a.route}: {len(nets)} nets")
    new, st = optimize(M, nets, max_nets=a.max_nets, steps=a.steps, lr=a.lr)
    write_route(nets, new, a.out)
    st["changed_nets"] = len(new)
    st["total_s"] = round(time.time() - t0, 1)
    log(json.dumps(st))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(st, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
