#!/usr/bin/env python3
"""ispd1819_gropt_dr.py - DR-aware variant of the GR-only layer optimizer (ispd1819_gropt.py) for ISPD'18/19.

ispd1819_gropt.py minimizes DGR's GR metric (500 * wire overflow + 4 * vias), which ignores the via demand CUGR2 puts
on the routing edges and rewards filling edges to capacity; routes optimized for it lose after Dr.CU detailed routing
(RESULTS/ISPD1819_NEWFLOW.md section 6). This variant optimizes the DR proxy of ispd1819_rrr.py (--dr):
    J = 500 * wire overflow + 4 * vias
      + W1 * sum_e [max(0, u_e + v_e - c_e) - max(0, u_e - c_e)]          (overflow caused by via demand)
      + WM * sum_e EW_e * max(0, u_e + v_e - (1 - m) c_e)                  (spare-capacity hinge)
with v_e = CUGR2's via demand (GridGraph::commitVia: a via (l, l+1) at a G-cell adds minLen / (lower + higher edge
length) * 2 to the edges next to it on both layers) and EW_e = ispd1819_rrr.dr_weights (blockage / pin density).
Relaxation as in gropt (softmax per straight run): the expected via demand of a junction is dm times the probability
that its via stack covers that via layer, P(min <= z < max) = 1 - prod_r F_r(z) [fixed <= z] - prod_r (1 - F_r(z))
[fixed > z], the hinges are softplus. Each rounding is scored exactly and the best one (start included) is written.
--pin_rule cugr2 keeps CUGR2's pin stacks [lo, lo + 2] in the rebuilt routes (and in the via demand).
NEW file; ispd1819_gropt / ispd1819_rrr / ispd1819_to_igr / route_export are imported read-only.

  python ispd1819_gropt_dr.py --model D --route in.route --out out.route [--pin_rule cugr2] [--dr_margin 0.1 ...]
  python ispd1819_gropt_dr.py --self_test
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
import ispd1819_to_igr as IG                                 # read-only
import ispd1819_gropt as G                                   # read-only (decompose, read_route, write_route)
import ispd1819_rrr as RR                                    # read-only (dr_weights, Router for the self-test)

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))


def log(m):
    print(f"[gropt_dr {time.strftime('%H:%M:%S')}] {m}", flush=True)


def via_points(M, segs_iter):
    """[(z, x, y)] of every via (z, z+1) in the given segments"""
    pts = []
    for segs in segs_iter:
        for xl, yl, zl, xh, yh, zh in segs:
            if zl != zh and xl == xh and yl == yh:
                for z in range(min(zl, zh), max(zl, zh)):
                    pts.append((z, xl, yl))
    return pts


def via_entries(M, pts):
    """CUGR2 via demand of via points [(z, x, y)] -> flat edge keys (l * X * Y + x * Y + y) and demand per entry"""
    L, X, Y = M["L"], M["X"], M["Y"]
    if not len(pts):
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    a = np.asarray(pts, dtype=np.int64).reshape(-1, 3)
    keys, dms = [], []
    for side in (0, 1):
        for up in (0, 1):
            l = a[:, 0] + up
            ok = (l >= IG.MIN_ROUTING_LAYER) & (l < L)
            ll, x, y = l[ok], a[ok, 1], a[ok, 2]
            d = np.array(M["dirs"])[ll]
            e = np.where(d == 0, 0, 1)
            c = np.where(e == 0, x, y)
            n = np.where(e == 0, X, Y)
            lo_len = np.where(c > 0, np.where(e == 0, M["ex"][np.clip(c - 1, 0, X - 2)], M["ey"][np.clip(c - 1, 0, Y - 2)]), 0)
            hi_len = np.where(c < n - 1, np.where(e == 0, M["ex"][np.clip(c, 0, X - 2)], M["ey"][np.clip(c, 0, Y - 2)]), 0)
            tot = lo_len + hi_len
            dm = np.where(tot > 0, np.asarray(M["minlen"])[ll] / np.maximum(tot, 1) * IG.VIA_MULTIPLIER, 0.0)
            if side == 0:
                m = (lo_len > 0)
                ex_, ey_ = np.where(e == 0, x - 1, x), np.where(e == 0, y, y - 1)
            else:
                m = (hi_len > 0)
                ex_, ey_ = x, y
            keys.append((ll * X * Y + ex_ * Y + ey_)[m])
            dms.append(dm[m])
    return np.concatenate(keys), np.concatenate(dms)


def rebuild(runs, layers, pin_fix):
    """gropt.rebuild with the fixed layers of every pin G-cell ((lo,) as routed, (lo, hi) under CUGR2's pin rule)"""
    wires, span = [], defaultdict(list)
    for (d, fixed, lo, hi, _, p0, p1), z in zip(runs, layers):
        wires.append((lo, fixed, z, hi, fixed, z) if d == 0 else (fixed, lo, z, fixed, hi, z))
        span[p0].append(z)
        span[p1].append(z)
    for p, zs in pin_fix.items():
        span[p].extend(zs)
    vias = []
    for (x, y), zs in span.items():
        a, b = min(zs), max(zs)
        if b > a:
            vias.append((x, y, a, x, y, b))
    return wires + vias


def optimize(M, nets, dr, pin_rule="cugr2", max_nets=200000, steps=150, lr=0.1, strength=4.0, beta=4.0,
             check_every=10, t0=1.0, t_end=0.1):
    L, X, Y = M["L"], M["X"], M["Y"]
    dirs = M["dirs"]
    Hc = [z for z in range(1, L) if dirs[z] == 0]
    Vc = [z for z in range(1, L) if dirs[z] == 1]
    K = max(len(Hc), len(Vc))
    px, py = M["px"], M["py"]
    pins = {nm: p for _, nm, _, p in M["nets"]}
    cap = np.maximum(M["cap"], 0.0)
    m_, wm, w1 = dr["m"], dr["wm"], dr["w1"]
    EW = RR.dr_weights(M, cap, dr)
    U = IG.Usage(M)
    for _, segs in nets:
        for s in segs:
            U.add(s)
    Ufull = U.usage().astype(np.float64)
    k_all, dm_all = via_entries(M, via_points(M, (segs for _, segs in nets)))
    VDfull = np.bincount(k_all, weights=dm_all, minlength=L * X * Y).reshape(L, X, Y)
    slack1 = np.maximum(Ufull + VDfull - (1.0 - m_) * cap + 1.0, 0.0)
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
    order = np.lexsort((-nvias, -hot))
    sel = []
    stats = dict(nets=len(nets), hot_nets=int((hot > 0).sum()), tried=0, frozen=0)
    for i in order[:max_nets]:
        name, segs = nets[i]
        stats["tried"] += 1
        pp = pins.get(name, [])
        dec = G.decompose(segs, pp, dirs, Hc, Vc, px, py)
        if dec is None:
            stats["frozen"] += 1
            continue
        runs, (wl0, v0) = dec
        pin_fix = {(x, y): ((lo, max(lo, hi)) if pin_rule == "cugr2" else (lo,)) for x, y, lo, hi in pp}
        cur_layers = [(Hc if r[0] == 0 else Vc)[r[4]] for r in runs]
        rb = rebuild(runs, cur_layers, pin_fix)
        wl1 = sum((px[s[3]] - px[s[0]]) if s[1] == s[4] else (py[s[4]] - py[s[1]]) for s in rb if s[2] == s[5])
        v1 = sum(s[5] - s[2] for s in rb if s[2] != s[5])
        if wl1 > wl0 or v1 > v0:
            stats["frozen"] += 1
            continue
        sel.append((i, runs, pin_fix))
    log(f"selected {len(sel)} nets ({stats['frozen']} frozen of {stats['tried']} tried; {stats['hot_nets']} hot)")
    if not sel:
        return {}, stats
    Us = IG.Usage(M)
    for i, _, _ in sel:
        for s in nets[i][1]:
            Us.add(s)
    Ubg = Ufull - Us.usage()
    k_s, dm_s = via_entries(M, via_points(M, (nets[i][1] for i, _, _ in sel)))
    VDbg = VDfull - np.bincount(k_s, weights=dm_s, minlength=L * X * Y).reshape(L, X, Y)
    rd, rf, rlo, rhi, rcur, CL = [], [], [], [], [], []
    pt_id, pv_p, pv_r, pt_lo, pt_hi, pt_xy = {}, [], [], [], [], []
    run_of_net = []
    for j, (i, runs, pin_fix) in enumerate(sel):
        first = len(rd)
        for d, fixed, lo, hi, cur, p0, p1 in runs:
            r = len(rd)
            cands = Hc if d == 0 else Vc
            rd.append(d); rf.append(fixed); rlo.append(lo); rhi.append(hi); rcur.append(cur)
            CL.append(cands + [-1] * (K - len(cands)))
            for p in (p0, p1):
                key = (j, p)
                if key not in pt_id:
                    pt_id[key] = len(pt_lo)
                    fx = pin_fix.get(p)
                    pt_lo.append(min(fx) if fx else -1)
                    pt_hi.append(max(fx) if fx else -1)
                    pt_xy.append(p)
                pv_p.append(pt_id[key]); pv_r.append(r)
        for p, fx in pin_fix.items():
            if (j, p) not in pt_id:
                pt_id[(j, p)] = len(pt_lo)
                pt_lo.append(min(fx)); pt_hi.append(max(fx)); pt_xy.append(p)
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
    # via entries of every junction and via layer: (junction, z, edge key, dm)
    P = len(pt_lo)
    pxy = np.array(pt_xy, dtype=np.int64).reshape(-1, 2)
    vkeys, vdm, vsrc = [], [], []
    for z in range(L - 1):
        pts = np.column_stack([np.full(P, z), pxy[:, 0], pxy[:, 1]])
        k_z, d_z = via_entries(M, pts)
        # via_entries returns the entries grouped by (side, up) with these masks: rebuild the junction index
        jj = []
        for side in (0, 1):
            for up in (0, 1):
                l = z + up
                if l < IG.MIN_ROUTING_LAYER or l >= L:
                    continue
                e = 0 if dirs[l] == 0 else 1
                c = pxy[:, 0] if e == 0 else pxy[:, 1]
                n = X if e == 0 else Y
                okm = (c > 0) if side == 0 else (c < n - 1)
                jj.append(np.nonzero(okm)[0])
        jj = np.concatenate(jj) if jj else np.zeros(0, dtype=np.int64)
        assert len(jj) == len(k_z)
        vkeys.append(k_z); vdm.append(d_z); vsrc.append(jj * (L - 1) + z)
    vkeys, vdm, vsrc = np.concatenate(vkeys), np.concatenate(vdm), np.concatenate(vsrc)
    T, inv_all = np.unique(np.concatenate([f.ravel(), vkeys]), return_inverse=True)
    inv = inv_all[:f.size].reshape(f.shape)
    vinv = inv_all[f.size:]
    capT = cap.ravel()[T]
    UbgT = Ubg.ravel()[T]
    VDbgT = VDbg.ravel()[T]
    EWT = EW.ravel()[T]
    valid = CL >= 0
    pv_p = np.array(pv_p, dtype=np.int64)
    pv_r = np.array(pv_r, dtype=np.int64)
    plo = np.array(pt_lo, dtype=np.int64)
    phi = np.array(pt_hi, dtype=np.int64)
    log(f"problem: {Rn} runs, {len(inc_r)} incidences x {K} layers, {P} junctions, {len(vkeys)} via-demand entries, "
        f"{len(T)} edge-layer cells")

    def exact(choice):
        lay = CL[np.arange(Rn), choice]
        t_idx = inv[np.arange(len(inc_r)), choice[inc_r]]
        uT = UbgT + np.bincount(t_idx, minlength=len(T))
        mn = np.where(plo >= 0, plo, 10 ** 6).astype(np.int64)
        mx = np.where(phi >= 0, phi, -1).astype(np.int64)
        np.minimum.at(mn, pv_p, lay[pv_r])
        np.maximum.at(mx, pv_p, lay[pv_r])
        ok = mx >= mn
        vias = int((mx - mn)[ok].sum())
        jz_j, jz_z = vsrc // (L - 1), vsrc % (L - 1)
        cov = (mn[jz_j] <= jz_z) & (jz_z < mx[jz_j])
        vT = VDbgT + np.bincount(vinv[cov], weights=vdm[cov], minlength=len(T))
        of = float(np.where((uT > 0) & (uT > capT), uT - capT, 0.0).sum())
        vo = float((np.maximum(uT + vT - capT, 0.0) - np.maximum(uT - capT, 0.0)).sum())
        mp = float((EWT * np.maximum(uT + vT - (1.0 - m_) * capT, 0.0)).sum())
        return IG.W_OF * of + IG.W_VIA * vias + w1 * vo + wm * mp, of, vias, vo, mp

    th = torch.zeros((Rn, K), dtype=torch.float32)
    th[torch.arange(Rn), torch.as_tensor(rcur)] = strength
    th[~torch.as_tensor(valid)] = -1e4
    th.requires_grad_(True)
    inc_r_t, inv_t = torch.as_tensor(inc_r), torch.as_tensor(inv)
    capT_t = torch.as_tensor(capT, dtype=torch.float32)
    UbgT_t = torch.as_tensor(UbgT, dtype=torch.float32)
    VDbgT_t = torch.as_tensor(VDbgT, dtype=torch.float32)
    EWT_t = torch.as_tensor(EWT, dtype=torch.float32)
    leq = torch.as_tensor((CL[:, :, None] <= np.arange(L)[None, None, :]) & valid[:, :, None], dtype=torch.float32)
    zz = torch.arange(L)[None, :]
    plo_t, phi_t = torch.as_tensor(plo), torch.as_tensor(phi)
    pin_le = torch.where(phi_t[:, None] >= 0, (phi_t[:, None] <= zz).float(), torch.ones(1))   # all fixed <= z
    pin_gt = torch.where(plo_t[:, None] >= 0, (plo_t[:, None] > zz).float(), torch.ones(1))    # all fixed > z
    pv_p_t, pv_r_t = torch.as_tensor(pv_p), torch.as_tensor(pv_r)
    validf = torch.as_tensor(valid)
    vinv_t, vdm_t, vsrc_t = torch.as_tensor(vinv), torch.as_tensor(vdm, dtype=torch.float32), torch.as_tensor(vsrc)
    sp = lambda v: torch.nn.functional.softplus(beta * v) / beta

    def relaxed(tau):
        p = torch.softmax(th / tau, dim=1)
        uT = UbgT_t.index_add(0, inv_t.reshape(-1), p[inc_r_t].reshape(-1) * validf[inc_r_t].reshape(-1).float())
        F = torch.einsum("rk,rkz->rz", p, leq).clamp(1e-7, 1 - 1e-7)
        sle = torch.zeros((P, L)).index_add(0, pv_p_t, torch.log(F)[pv_r_t])
        sgt = torch.zeros((P, L)).index_add(0, pv_p_t, torch.log1p(-F)[pv_r_t])
        q = (1.0 - torch.exp(sle) * pin_le - torch.exp(sgt) * pin_gt)[:, :L - 1].clamp_min(0)
        vT = VDbgT_t.index_add(0, vinv_t, vdm_t * q.reshape(-1)[vsrc_t])
        of = sp(uT - capT_t).sum()
        vo = (sp(uT + vT - capT_t) - sp(uT - capT_t)).sum()
        mp = (EWT_t * sp(uT + vT - (1.0 - m_) * capT_t)).sum()
        return IG.W_OF * of + IG.W_VIA * q.sum() + w1 * vo + wm * mp, of, q.sum()

    best_choice = rcur.copy()
    best = exact(best_choice)
    start = best
    log(f"start: J={best[0]:.1f} of={best[1]:.2f} vias={best[2]} via-demand OF={best[3]:.2f} margin={best[4]:.2f}")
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
                log(f"step {k + 1}: relaxed J={J.item():.1f} | rounded J={e[0]:.1f} | best {best[0]:.1f}")
    stats.update(runs=int(Rn), junctions=int(P), via_entries=int(len(vkeys)), steps=steps,
                 opt_s=round(time.time() - t2, 1), start_J=round(start[0], 3), best_J=round(best[0], 3),
                 start_vias=int(start[2]), best_vias=int(best[2]), start_via_demand_of=round(start[3], 3),
                 best_via_demand_of=round(best[3], 3), start_margin=round(start[4], 3), best_margin=round(best[4], 3),
                 runs_moved=int((best_choice != rcur).sum()))
    new = {}
    lay = CL[np.arange(Rn), best_choice]
    for j, (i, runs, pin_fix) in enumerate(sel):          # every selected net as modelled (as gropt does)
        a_, b_ = run_of_net[j]
        new[i] = rebuild(runs, [int(z) for z in lay[a_:b_]], pin_fix)
    return new, stats


def self_test():
    """gropt's toy (a blocked Metal3 edge) under the DR proxy: the optimizer's exact gain equals the drop of the
    full-route DR proxy computed independently by ispd1819_rrr.Router (C via demand), and it is never worse."""
    d = tempfile.mkdtemp(prefix="groptdr_")
    IG._toy_dump(d)
    out = os.path.join(d, "model")
    IG.convert(d, os.path.join(d, "t.def"), os.path.join(d, "t.lef"), out, "toy")
    M = IG.load_model(out)
    M["cap"][:] = 0.0
    M["cap"][1:] = 2.0
    M["cap"][2, 2, 1] = 0.0
    route = os.path.join(d, "in.route")
    with open(route, "w") as fh:
        fh.write("n0\n(\n1 1 0 1 1 2\n1 1 2 4 1 2\n4 1 1 4 1 2\n4 1 1 4 4 1\n4 4 0 4 4 1\n)\n")
        fh.write("n1\n(\n)\nn2\n(\n)\nn3\n(\n)\n")
    nets = G.read_route(route)
    nets, _ = RR.restore_pin_stacks(M, [(n, np.array(s, dtype=np.int32).reshape(-1, 6)) for n, s in nets])
    nets = [(n, [tuple(int(v) for v in r) for r in s.tolist()]) for n, s in nets]
    dr = dict(m=0.2, wm=100.0, w1=500.0, b_blk=1.0, b_pin=1.0, p0=4.0)
    ok = True
    for rule in ("cugr2",):
        p0 = RR.Router(M, [(n, np.array(s, dtype=np.int32).reshape(-1, 6)) for n, s in nets], rule, dr).metrics()
        new, st = optimize(M, nets, dr, pin_rule=rule, steps=60, check_every=5)
        outn = [(n, np.array(new.get(i, s), dtype=np.int32).reshape(-1, 6)) for i, (n, s) in enumerate(nets)]
        p1 = RR.Router(M, outn, rule, dr).metrics()
        gain_full = p0["score_proxy_exact"] - p1["score_proxy_exact"]
        gain_opt = st["start_J"] - st["best_J"]
        c = abs(gain_full - gain_opt) < 1e-3 and gain_opt >= 0 and st["runs_moved"] > 0 and p1["overflow"] == 0
        print(f"  blocked Metal3 edge, DR proxy ({rule}): optimizer gain {gain_opt:.3f} == full-route proxy drop "
              f"{gain_full:.3f} (OF {p0['overflow']} -> {p1['overflow']}, runs moved {st['runs_moved']}): {c}")
        ok &= c
    import shutil
    shutil.rmtree(d, ignore_errors=True)
    print("SELF-TEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--route")
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--pin_rule", choices=["asrouted", "cugr2"], default="cugr2")
    ap.add_argument("--max_nets", type=int, default=200000)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--dr_margin", type=float, default=0.1)
    ap.add_argument("--dr_wm", type=float, default=100.0)
    ap.add_argument("--dr_w1", type=float, default=500.0)
    ap.add_argument("--dr_blk", type=float, default=1.0)
    ap.add_argument("--dr_pin", type=float, default=1.0)
    ap.add_argument("--dr_p0", type=float, default=4.0)
    ap.add_argument("--self_test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    t0 = time.time()
    M = IG.load_model(a.model)
    nets = G.read_route(a.route)
    dr = dict(m=a.dr_margin, wm=a.dr_wm, w1=a.dr_w1, b_blk=a.dr_blk, b_pin=a.dr_pin, p0=a.dr_p0)
    log(f"{a.route}: {len(nets)} nets, DR proxy {dr}, pin rule {a.pin_rule}")
    new, st = optimize(M, nets, dr, pin_rule=a.pin_rule, max_nets=a.max_nets, steps=a.steps, lr=a.lr)
    G.write_route(nets, new, a.out)
    st["changed_nets"] = len(new)
    st["total_s"] = round(time.time() - t0, 1)
    log(json.dumps(st))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(st, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
