#!/usr/bin/env python3
"""ispd1819_rrr_adm.py (12 Nov 2026, NEW copy of experiments/dr2019_2026-11-11/ispd1819_rrr.py; that file is not edited).
ONLY CHANGE: the DR-aware spare-capacity hinge can use a per-edge margin map (--adm_map map.npz) instead of one margin for
the whole chip ("congestion-adaptive local margin"); `admmap` builds the map from the first route (and the pin density)
with one fixed rule, the same on every design (see cmd_admmap). Everything else is the original code.

ispd1819_rrr.py - overflow-removal stage of the ISPD'18/19 new flow (RESULTS/ISPD1819_NEWFLOW.md): negotiated-
congestion rip-up and reroute on CUGR2's G-cell model under DGR's objective, then an exact keep-if-better reroute pass.

Why. The public InstantGR (ICCAD'24 release) routes with L-shapes, rips up the overflowed nets once and reroutes them
with L-shape-plus-detour patterns, then stops: no maze routing, no iterative rip-up and reroute. On CUGR2's 5-layer
ISPD'18/19 models that leaves 25k-290k units of wire overflow (CUGR2: 0-37), and the layer-only optimizer
(ispd1819_gropt.py) cannot remove 2-D overflow.

Method.
  * 3-D grid = CUGR2's model (ispd1819_to_igr.load_model): wires only in each layer's preferred direction on the
    routing layers (Metal2..Metal5), vias anywhere (down to Metal1 only at the net's pin G-cells). The cost of a path
    is exactly what it adds to
        score = 500 * overflow + 4 * vias + 0.5 * wirelength          (DGR DAC'24 / ICCAD'19 weights)
    given every other net: 0.5 * edge length / M2 pitch per wire edge, 4 per via, 500 * the exact marginal overflow
    of the edge, min(1, max(0, usage + 1 - capacity)) (CUGR2's printStatistics overflow: wires only, per edge).
  * Negotiation (PathFinder): every iteration rips up and reroutes each net that touches an overflowed edge, one net
    at a time (or all at once, --ripup all, as CUGR2's stage 3), in ascending bounding-box half-perimeter (CUGR2's
    order). After the iteration every still-overflowed edge gets history += HIST * (one median G-cell step) *
    overflow, added to its cost from then on. The search window always contains the net's current route, and a net
    whose new route still sits on an overflowed edge gets MARGIN_FACTOR (4) times the margin next time, up to the
    whole chip: on these chips almost all overflow left after pattern routing is on zero-capacity (macro) edges
    crossed by long nets, which must detour around the macro. The best solution (CUGR2-exact integer score) is kept;
    stop when it has not improved for PATIENCE iterations, no net touches overflow, or the time budget is spent.
  * Router: multi-pin A* inside the window (pin bounding box grown by the margin); Prim-style growth (each search
    starts from the whole current tree and stops at the nearest unconnected pin); consistent heuristic = cheapest wire
    cost per G-cell times the distance to the bounding box of the unconnected pins.
  * Exact reroute pass (--polish): nets are ripped up and rerouted with the exact objective (no history); the new
    route is kept only if its exact cost given all other nets is lower than the old route's, so the CUGR2-exact score
    never increases (an open old route is always replaced).
  * Pin convention. CUGR2 extends every pin's via stack to two layers above the pin layer and counts those vias.
    --pin_rule cugr2 routes and scores under that rule (pin = node set [lo, hi] of pins.txt, the fixed stack paid);
    asrouted (the InstantGR / gropt convention of the new flow) connects each pin at its pin layer only. `pinrule`
    scores any route under CUGR2's rule (restores the stacks) for apples-to-apples tables against CUGR2 / DGR.
The search core is C, compiled on first use (gcc / cc, -O3) into experiments/ispd1819/.rrr_build and loaded with
ctypes (the env has no numba). NEW file; ispd1819_to_igr is imported read-only.

  python ispd1819_rrr.py rrr --model D --route in.route --out out.route [--pin_rule asrouted|cugr2] [--budget S]
                             [--polish all|changed|none] [--polish_budget S] [--json J]
  python ispd1819_rrr.py pinrule --model D --route R --json J [--out R2]
  python ispd1819_rrr.py pick a.json b.json ...        # prints the json with the lowest score_dgr
  python ispd1819_rrr.py --self_test
"""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import ispd1819_to_igr as IG                                 # NEW sibling, read-only use

_C_SRC = r"""
#include <stdlib.h>
#include <string.h>
#include <limits.h>

static int L_ = 0, X_ = 0, Y_ = 0, MINL_ = 1;
static int DIRS_[64];
static const double *CAP_ = 0;
static int *USE_ = 0;
static const double *HIST_ = 0;
static const long long *EX_ = 0, *EY_ = 0;
static double WLW_ = 0.0, VIAW_ = 4.0, OFW_ = 500.0, PRES_ = 1.0, HISTW_ = 1.0, HX_ = 0.0, HY_ = 0.0;
static int BX0_, BX1_, BY0_, BY1_;
static double *dist_ = 0;
static int *prev_ = 0, *cellpin_ = 0, *tnodes_ = 0, *path_ = 0;
static unsigned *seen_ = 0, *closed_ = 0, *tree_ = 0, *viat_ = 0;
static size_t wcap_ = 0, ccap_ = 0, tcap_ = 0, tn_ = 0, pcap_ = 0;
static unsigned gen_ = 0, tgen_ = 0;
typedef struct { double k; int n; } HItem;
static HItem *heap_ = 0;
static size_t hcap_ = 0, hn_ = 0;
static long long nexp_ = 0;
/* DR-aware mode (off by default): CUGR2 via demand VD_ on the edges next to every via, a via-demand overflow term
   W1 * (max(0, u + v - c) - max(0, u - c)) and a spare-capacity hinge WM * EW * max(0, u + v - (1 - m) c) per edge */
static int DRON_ = 0;
static double *VD_ = 0;
static const double *EW_ = 0;
static double MARG_ = 0.0, WM_ = 0.0, W1_ = 0.0, VM_ = 2.0;
static const double *MARGA_ = 0;          /* per-edge margin map (ispd1819_rrr_adm.py); 0 = the scalar MARG_ everywhere */
static double MINLEN_[64];

#define IDX3(z, x, y) (((size_t)(z) * (size_t)X_ + (size_t)(x)) * (size_t)Y_ + (size_t)(y))

int rrr_init(int L, int X, int Y, const int *dirs, const double *cap, int *use, const double *hist,
             const long long *ex, const long long *ey, int minl, double wlw, double viaw, double ofw)
{
    int z, i;
    long long mx = LLONG_MAX, my = LLONG_MAX;
    if (L > 64 || L < 2 || X < 1 || Y < 1) return -1;
    L_ = L; X_ = X; Y_ = Y; MINL_ = minl;
    for (z = 0; z < L; z++) DIRS_[z] = dirs[z];
    CAP_ = cap; USE_ = use; HIST_ = hist; EX_ = ex; EY_ = ey;
    WLW_ = wlw; VIAW_ = viaw; OFW_ = ofw; PRES_ = 1.0; HISTW_ = 1.0;
    DRON_ = 0; MARGA_ = 0;
    for (i = 0; i + 1 < X; i++) if (ex[i] < mx) mx = ex[i];
    for (i = 0; i + 1 < Y; i++) if (ey[i] < my) my = ey[i];
    HX_ = (X > 1 && mx > 0) ? wlw * (double)mx : 0.0;
    HY_ = (Y > 1 && my > 0) ? wlw * (double)my : 0.0;
    return 0;
}

void rrr_set_params(double pres, double histw, double ofw, double viaw)
{
    PRES_ = pres; HISTW_ = histw; OFW_ = ofw; VIAW_ = viaw;
}

long long rrr_expansions(void) { return nexp_; }

int rrr_set_dr(int on, double *vd, const double *ew, double m, double wm, double w1, double vm, const double *minlen)
{
    int z;
    DRON_ = on; VD_ = vd; EW_ = ew; MARG_ = m; WM_ = wm; W1_ = w1; VM_ = vm;
    for (z = 0; z < L_ && z < 64; z++) MINLEN_[z] = minlen[z];
    return 0;
}

int rrr_set_margin_map(const double *marg)
{
    MARGA_ = marg;
    return 0;
}

/* DR terms of edge i at wire usage u and via demand v */
static inline double drf(size_t i, double u, double v)
{
    double mg = MARGA_ ? MARGA_[i] : MARG_;
    double c = CAP_[i], a = u + v - c, b = u - c, h = u + v - (1.0 - mg) * c;
    a = a > 0.0 ? a : 0.0; b = b > 0.0 ? b : 0.0; h = h > 0.0 ? h : 0.0;
    return W1_ * (a - b) + WM_ * EW_[i] * h;
}

/* GridGraph::commitVia: a via at (x, y) touching layer l loads the edges next to (x, y) on l with
   minLen(l) / (lower + higher edge length) * via_multiplier; returns that demand and the edge indices (or -1) */
static inline double via_dm(int l, int x, int y, long long *e0, long long *e1)
{
    double lo = 0.0, hi = 0.0;
    *e0 = -1; *e1 = -1;
    if (l < MINL_ || l >= L_) return 0.0;
    if (DIRS_[l] == 0) {
        if (x > 0) { lo = (double)EX_[x - 1]; *e0 = (long long)IDX3(l, x - 1, y); }
        if (x < X_ - 1) { hi = (double)EX_[x]; *e1 = (long long)IDX3(l, x, y); }
    } else if (DIRS_[l] == 1) {
        if (y > 0) { lo = (double)EY_[y - 1]; *e0 = (long long)IDX3(l, x, y - 1); }
        if (y < Y_ - 1) { hi = (double)EY_[y]; *e1 = (long long)IDX3(l, x, y); }
    } else return 0.0;
    if (lo + hi <= 0.0) return 0.0;
    return MINLEN_[l] / (lo + hi) * VM_;
}

static inline void via_load(int z, int x, int y, double sign)
{
    int l;
    for (l = z; l <= z + 1; l++) {
        long long e0, e1;
        double dm = via_dm(l, x, y, &e0, &e1);
        if (dm <= 0.0) continue;
        if (e0 >= 0) VD_[e0] += sign * dm;
        if (e1 >= 0) VD_[e1] += sign * dm;
    }
}

/* cost of one more via (z, z+1) at (x, y): 4, plus in DR mode the change of the DR terms on the loaded edges */
static inline double vcost(int z, int x, int y)
{
    double c = VIAW_;
    int l;
    if (!DRON_) return c;
    for (l = z; l <= z + 1; l++) {
        long long e0, e1;
        double dm = via_dm(l, x, y, &e0, &e1);
        if (dm <= 0.0) continue;
        if (e0 >= 0) c += drf((size_t)e0, (double)USE_[e0], VD_[e0] + dm) - drf((size_t)e0, (double)USE_[e0], VD_[e0]);
        if (e1 >= 0) c += drf((size_t)e1, (double)USE_[e1], VD_[e1] + dm) - drf((size_t)e1, (double)USE_[e1], VD_[e1]);
    }
    return c;
}

/* cost of one more wire of this net on edge (z, x, y): H edge (x,y)-(x+1,y) / V edge (x,y)-(x,y+1) */
static inline double ecost(int z, int x, int y, int d)
{
    size_t i = IDX3(z, x, y);
    double len = d == 0 ? (double)EX_[x] : (double)EY_[y];
    double o = (double)USE_[i] + 1.0 - CAP_[i];
    o = o < 0.0 ? 0.0 : (o > 1.0 ? 1.0 : o);
    double c = WLW_ * len + OFW_ * PRES_ * o + HISTW_ * HIST_[i];
    if (DRON_) c += drf(i, (double)USE_[i] + 1.0, VD_[i]) - drf(i, (double)USE_[i], VD_[i]);
    return c;
}

static inline double heur(int x, int y)
{
    int dx = x < BX0_ ? BX0_ - x : (x > BX1_ ? x - BX1_ : 0);
    int dy = y < BY0_ ? BY0_ - y : (y > BY1_ ? y - BY1_ : 0);
    return HX_ * (double)dx + HY_ * (double)dy;
}

static int hpush(double k, int n)
{
    size_t i;
    if (hn_ == hcap_) {
        size_t nc = hcap_ ? 2 * hcap_ : 4096;
        HItem *p = (HItem *)realloc(heap_, nc * sizeof(HItem));
        if (!p) return -1;
        heap_ = p; hcap_ = nc;
    }
    i = hn_++;
    while (i > 0) {
        size_t pa = (i - 1) >> 1;
        if (heap_[pa].k <= k) break;
        heap_[i] = heap_[pa];
        i = pa;
    }
    heap_[i].k = k; heap_[i].n = n;
    return 0;
}

static HItem hpop(void)
{
    HItem top = heap_[0];
    HItem last = heap_[--hn_];
    size_t i = 0;
    if (hn_ > 0) {
        for (;;) {
            size_t c = 2 * i + 1;
            if (c >= hn_) break;
            if (c + 1 < hn_ && heap_[c + 1].k < heap_[c].k) c++;
            if (heap_[c].k >= last.k) break;
            heap_[i] = heap_[c];
            i = c;
        }
        heap_[i] = last;
    }
    return top;
}

static int ensure_ws(size_t N)
{
    size_t nc;
    if (N <= wcap_) return 0;
    nc = N + N / 4 + 4096;
    free(dist_); free(prev_); free(seen_); free(closed_); free(tree_); free(viat_);
    dist_ = (double *)malloc(nc * sizeof(double));
    prev_ = (int *)malloc(nc * sizeof(int));
    seen_ = (unsigned *)calloc(nc, sizeof(unsigned));
    closed_ = (unsigned *)calloc(nc, sizeof(unsigned));
    tree_ = (unsigned *)calloc(nc, sizeof(unsigned));
    viat_ = (unsigned *)calloc(nc, sizeof(unsigned));
    if (!dist_ || !prev_ || !seen_ || !closed_ || !tree_ || !viat_) { wcap_ = 0; return -1; }
    wcap_ = nc; gen_ = 0; tgen_ = 0;
    return 0;
}

static void next_gen(void)
{
    if (++gen_ == 0) {
        memset(seen_, 0, wcap_ * sizeof(unsigned));
        memset(closed_, 0, wcap_ * sizeof(unsigned));
        gen_ = 1;
    }
}

static void next_tgen(void)
{
    if (++tgen_ == 0) {
        memset(tree_, 0, wcap_ * sizeof(unsigned));
        memset(viat_, 0, wcap_ * sizeof(unsigned));
        tgen_ = 1;
    }
}

static int tpush(int n)
{
    if (tn_ == tcap_) {
        size_t nc = tcap_ ? 2 * tcap_ : 1024;
        int *p = (int *)realloc(tnodes_, nc * sizeof(int));
        if (!p) return -1;
        tnodes_ = p; tcap_ = nc;
    }
    tnodes_[tn_++] = n;
    return 0;
}

static int emit(int *out, int maxout, int *nout, int xl, int yl, int zl, int xh, int yh, int zh)
{
    int *q, t;
    if (*nout >= maxout) return -1;
    q = out + 6 * (size_t)(*nout);
    if (zl != zh) { if (zl > zh) { t = zl; zl = zh; zh = t; } }
    else { if (xl > xh) { t = xl; xl = xh; xh = t; } if (yl > yh) { t = yl; yl = yh; yh = t; } }
    q[0] = xl; q[1] = yl; q[2] = zl; q[3] = xh; q[4] = yh; q[5] = zh;
    (*nout)++;
    return 0;
}

/* path_[pl-1] = tree node (source) ... path_[0] = reached pin node: emit merged runs, add nodes to the tree */
static int emit_path(size_t pl, int x0, int y0, int W, int H, int *out, int maxout, int *nout)
{
    int WH = W * H, type = -1, sx = 0, sy = 0, sz = 0, ex = 0, ey = 0, ez = 0;
    size_t k;
    for (k = pl - 1; k > 0; k--) {
        int a = path_[k], b = path_[k - 1];
        int za = a / WH, ra = a - za * WH, xa = ra / H + x0, ya = ra % H + y0;
        int zb = b / WH, rb = b - zb * WH, xb = rb / H + x0, yb = rb % H + y0;
        int t = (za != zb) ? 2 : (xa != xb ? 0 : 1);
        if (t == 2) viat_[za < zb ? a : b] = tgen_;
        if (t != type) {
            if (type >= 0 && emit(out, maxout, nout, sx, sy, sz, ex, ey, ez)) return -1;
            type = t; sx = xa; sy = ya; sz = za;
        }
        ex = xb; ey = yb; ez = zb;
        if (tree_[b] != tgen_) { tree_[b] = tgen_; if (tpush(b)) return -5; }
    }
    if (type >= 0 && emit(out, maxout, nout, sx, sy, sz, ex, ey, ez)) return -1;
    return 0;
}

/* the fixed via stack [tlo, thi] of pin p joins the tree; vias not yet in the tree are emitted and paid */
static int add_stack(const int *pins, int p, int x0, int y0, int W, int H, int *out, int maxout, int *nout,
                     double *total)
{
    int px = pins[4 * p], py = pins[4 * p + 1], tlo = pins[4 * p + 2], thi = pins[4 * p + 3];
    int WH = W * H, base = (px - x0) * H + (py - y0), z, run = -1;
    for (z = tlo; z <= thi; z++) {
        int n = z * WH + base;
        if (tree_[n] != tgen_) { tree_[n] = tgen_; if (tpush(n)) return -5; }
    }
    for (z = tlo; z < thi; z++) {
        int n = z * WH + base;
        if (viat_[n] != tgen_) {
            viat_[n] = tgen_;
            *total += vcost(z, px, py);
            if (run < 0) run = z;
        } else if (run >= 0) {
            if (emit(out, maxout, nout, px, py, run, px, py, z)) return -1;
            run = -1;
        }
    }
    if (run >= 0 && emit(out, maxout, nout, px, py, run, px, py, thi)) return -1;
    return 0;
}

#define RELAX(NB, NG, NX, NY) do { int nb_ = (NB); double ng_ = (NG);                                   \
        if (closed_[nb_] != gen_ && (seen_[nb_] != gen_ || ng_ < dist_[nb_])) {                         \
            dist_[nb_] = ng_; seen_[nb_] = gen_; prev_[nb_] = n;                                         \
            if (hpush(ng_ + heur((NX), (NY)), nb_)) { rc = -5; goto done; } } } while (0)

/* pins: np x (x, y, tlo, thi), distinct G-cells; window [x0,x1] x [y0,y1]. Returns #segments written to out
   (6 ints each), -1 if out is too small, < -1 on error. *cost_out = exact cost of the tree under the current costs. */
int rrr_route(const int *pins, int np, int x0, int y0, int x1, int y1, int *out, int maxout, double *cost_out)
{
    int W, H, WH, p, rc = 0, nout = 0, remaining;
    size_t WHs, Ns, t;
    double total = 0.0;
    char *conn;
    *cost_out = 0.0;
    if (np <= 0) return 0;
    if (x0 < 0 || y0 < 0 || x1 >= X_ || y1 >= Y_ || x1 < x0 || y1 < y0) return -3;
    W = x1 - x0 + 1; H = y1 - y0 + 1;
    WHs = (size_t)W * (size_t)H; Ns = WHs * (size_t)L_;
    if (Ns >= (size_t)INT_MAX) return -4;
    WH = (int)WHs;
    if (ensure_ws(Ns)) return -5;
    if (WHs > ccap_) {
        free(cellpin_);
        cellpin_ = (int *)malloc(WHs * sizeof(int));
        if (!cellpin_) { ccap_ = 0; return -5; }
        ccap_ = WHs;
    }
    memset(cellpin_, 0xff, WHs * sizeof(int));
    conn = (char *)calloc((size_t)np, 1);
    if (!conn) return -5;
    for (p = 0; p < np; p++) {
        int px = pins[4 * p], py = pins[4 * p + 1], c;
        if (px < x0 || px > x1 || py < y0 || py > y1 || pins[4 * p + 2] < 0 || pins[4 * p + 3] >= L_ ||
            pins[4 * p + 2] > pins[4 * p + 3]) { rc = -6; goto done; }
        c = (px - x0) * H + (py - y0);
        if (cellpin_[c] >= 0) { rc = -8; goto done; }
        cellpin_[c] = p;
    }
    next_tgen();
    tn_ = 0;
    rc = add_stack(pins, 0, x0, y0, W, H, out, maxout, &nout, &total);
    if (rc) goto done;
    conn[0] = 1;
    remaining = np - 1;
    while (remaining > 0) {
        int reached = -1, n, cp;
        size_t pl = 0;
        BX0_ = INT_MAX; BX1_ = INT_MIN; BY0_ = INT_MAX; BY1_ = INT_MIN;
        for (p = 0; p < np; p++) {
            if (conn[p]) continue;
            if (pins[4 * p] < BX0_) BX0_ = pins[4 * p];
            if (pins[4 * p] > BX1_) BX1_ = pins[4 * p];
            if (pins[4 * p + 1] < BY0_) BY0_ = pins[4 * p + 1];
            if (pins[4 * p + 1] > BY1_) BY1_ = pins[4 * p + 1];
        }
        next_gen();
        hn_ = 0;
        for (t = 0; t < tn_; t++) {
            int m = tnodes_[t], r = m % WH;
            dist_[m] = 0.0; seen_[m] = gen_; prev_[m] = -1;
            if (hpush(heur(r / H + x0, r % H + y0), m)) { rc = -5; goto done; }
        }
        while (hn_ > 0) {
            HItem it = hpop();
            int z, r, lx, ly, x, y;
            double g;
            n = it.n;
            if (closed_[n] == gen_) continue;
            closed_[n] = gen_;
            nexp_++;
            z = n / WH; r = n - z * WH; lx = r / H; ly = r - lx * H;
            cp = cellpin_[r];
            if (cp >= 0 && !conn[cp] && z >= pins[4 * cp + 2] && z <= pins[4 * cp + 3]) { reached = n; break; }
            g = dist_[n];
            x = lx + x0; y = ly + y0;
            if (z >= MINL_) {
                if (DIRS_[z] == 0) {
                    if (lx + 1 < W) RELAX(n + H, g + ecost(z, x, y, 0), x + 1, y);
                    if (lx > 0) RELAX(n - H, g + ecost(z, x - 1, y, 0), x - 1, y);
                } else if (DIRS_[z] == 1) {
                    if (ly + 1 < H) RELAX(n + 1, g + ecost(z, x, y, 1), x, y + 1);
                    if (ly > 0) RELAX(n - 1, g + ecost(z, x, y - 1, 1), x, y - 1);
                }
            }
            if (z + 1 < L_) RELAX(n + WH, g + vcost(z, x, y), x, y);
            if (z >= 1 && (z - 1 >= MINL_ || (cp >= 0 && z - 1 >= pins[4 * cp + 2]))) RELAX(n - WH, g + vcost(z - 1, x, y), x, y);
        }
        if (reached < 0) { rc = -7; goto done; }
        total += dist_[reached];
        n = reached;
        for (;;) {
            if (pl == pcap_) {
                size_t nc = pcap_ ? 2 * pcap_ : 4096;
                int *q = (int *)realloc(path_, nc * sizeof(int));
                if (!q) { rc = -5; goto done; }
                path_ = q; pcap_ = nc;
            }
            path_[pl++] = n;
            if (prev_[n] < 0) break;
            n = prev_[n];
        }
        rc = emit_path(pl, x0, y0, W, H, out, maxout, &nout);
        if (rc) goto done;
        cp = cellpin_[reached % WH];
        conn[cp] = 1;
        remaining--;
        rc = add_stack(pins, cp, x0, y0, W, H, out, maxout, &nout, &total);
        if (rc) goto done;
    }
    rc = nout;
    *cost_out = total;
done:
    free(conn);
    return rc;
}

/* add sign * (wires) to the usage; returns the wirelength change (DBU); vias / malformed segments via pointers.
   Same rules as ispd1819_to_igr.Usage (zero-length wires ignored, wrong-direction wires counted as bad). */
long long rrr_apply(const int *s, int n, int sign, long long *vias, long long *bad)
{
    long long wl = 0, v = 0, b = 0;
    int i, x, y, t;
    for (i = 0; i < n; i++) {
        const int *q = s + 6 * (size_t)i;
        int xl = q[0], yl = q[1], zl = q[2], xh = q[3], yh = q[4], zh = q[5], z = zl;
        if (zl != zh) {
            if (xl != xh || yl != yh) { b++; continue; }
            v += (long long)sign * (zh > zl ? zh - zl : zl - zh);
            if (DRON_) { int a0 = zl < zh ? zl : zh, a1 = zl < zh ? zh : zl, zz;
                for (zz = a0; zz < a1; zz++) if (zz >= 0 && zz + 1 < L_ && xl >= 0 && yl >= 0 && xl < X_ && yl < Y_)
                    via_load(zz, xl, yl, (double)sign); }
            continue;
        }
        if (xl > xh) { t = xl; xl = xh; xh = t; }
        if (yl > yh) { t = yl; yl = yh; yh = t; }
        if (xl == xh && yl == yh) continue;
        if (z < MINL_ || z >= L_ || xl < 0 || yl < 0 || xh >= X_ || yh >= Y_) { b++; continue; }
        if (DIRS_[z] == 0 && yl == yh) {
            for (x = xl; x < xh; x++) { USE_[IDX3(z, x, yl)] += sign; wl += (long long)sign * EX_[x]; }
        } else if (DIRS_[z] == 1 && xl == xh) {
            for (y = yl; y < yh; y++) { USE_[IDX3(z, xl, y)] += sign; wl += (long long)sign * EY_[y]; }
        } else b++;
    }
    *vias = v; *bad = b;
    return wl;
}

/* per net: number of its wire edges (with multiplicity) that are overflowed (usage > 0 and usage > capacity) */
void rrr_hot(const int *s, const long long *off, int nnets, int *out)
{
    int i, x, y, t;
    long long k;
    for (i = 0; i < nnets; i++) {
        int cnt = 0;
        for (k = off[i]; k < off[i + 1]; k++) {
            const int *q = s + 6 * k;
            int xl = q[0], yl = q[1], zl = q[2], xh = q[3], yh = q[4], zh = q[5], z = zl;
            if (zl != zh) continue;
            if (xl > xh) { t = xl; xl = xh; xh = t; }
            if (yl > yh) { t = yl; yl = yh; yh = t; }
            if (z < MINL_ || z >= L_) continue;
            if (DIRS_[z] == 0 && yl == yh) {
                for (x = xl; x < xh; x++) { size_t j = IDX3(z, x, yl); if (USE_[j] > 0 && (double)USE_[j] + (DRON_ ? VD_[j] : 0.0) > CAP_[j] + (DRON_ ? 1e-9 : 0.0)) cnt++; }
            } else if (DIRS_[z] == 1 && xl == xh) {
                for (y = yl; y < yh; y++) { size_t j = IDX3(z, xl, y); if (USE_[j] > 0 && (double)USE_[j] + (DRON_ ? VD_[j] : 0.0) > CAP_[j] + (DRON_ ? 1e-9 : 0.0)) cnt++; }
            }
        }
        out[i] = cnt;
    }
}

/* exact cost (current params) of adding an existing route given the current usage (the net itself ripped up);
   repeated edges are priced incrementally, so the result equals the change of the objective */
double rrr_cost(const int *s, int n)
{
    double c = 0.0;
    int i, x, y, t, pass;
    for (pass = 0; pass < 2; pass++) {
        for (i = 0; i < n; i++) {
            const int *q = s + 6 * (size_t)i;
            int xl = q[0], yl = q[1], zl = q[2], xh = q[3], yh = q[4], zh = q[5], z = zl;
            if (zl != zh) {
                if (xl != xh || yl != yh) continue;
                if (!DRON_) {
                    if (pass == 0) c += VIAW_ * (double)(zh > zl ? zh - zl : zl - zh);
                } else {
                    int a0 = zl < zh ? zl : zh, a1 = zl < zh ? zh : zl, zz;
                    for (zz = a0; zz < a1; zz++) {
                        if (zz < 0 || zz + 1 >= L_ || xl < 0 || yl < 0 || xl >= X_ || yl >= Y_) continue;
                        if (pass == 0) { c += vcost(zz, xl, yl); via_load(zz, xl, yl, 1.0); }
                        else via_load(zz, xl, yl, -1.0);
                    }
                }
                continue;
            }
            if (xl > xh) { t = xl; xl = xh; xh = t; }
            if (yl > yh) { t = yl; yl = yh; yh = t; }
            if (z < MINL_ || z >= L_ || xl < 0 || yl < 0 || xh >= X_ || yh >= Y_) continue;
            if (DIRS_[z] == 0 && yl == yh) {
                for (x = xl; x < xh; x++) {
                    if (pass == 0) { c += ecost(z, x, yl, 0); USE_[IDX3(z, x, yl)]++; }
                    else USE_[IDX3(z, x, yl)]--;
                }
            } else if (DIRS_[z] == 1 && xl == xh) {
                for (y = yl; y < yh; y++) {
                    if (pass == 0) { c += ecost(z, xl, y, 1); USE_[IDX3(z, xl, y)]++; }
                    else USE_[IDX3(z, xl, y)]--;
                }
            }
        }
    }
    return c;
}

/* 1 if the route connects every pin node (x, y, tlo), 0 if not, < 0 on error. Adjacency = inside a segment only. */
int rrr_connected(const int *s, int n, const int *pins, int np)
{
    int x0 = INT_MAX, y0 = INT_MAX, x1 = INT_MIN, y1 = INT_MIN, i, p, W, H, WH, head = 0, tail = 0, ok = 1;
    size_t N;
    unsigned char *f, *vis;
    int *q;
    if (np <= 1) return 1;
    for (p = 0; p < np; p++) {
        if (pins[4 * p] < x0) x0 = pins[4 * p];
        if (pins[4 * p] > x1) x1 = pins[4 * p];
        if (pins[4 * p + 1] < y0) y0 = pins[4 * p + 1];
        if (pins[4 * p + 1] > y1) y1 = pins[4 * p + 1];
    }
    for (i = 0; i < n; i++) {
        const int *r = s + 6 * (size_t)i;
        if (r[0] < x0) x0 = r[0];
        if (r[3] < x0) x0 = r[3];
        if (r[0] > x1) x1 = r[0];
        if (r[3] > x1) x1 = r[3];
        if (r[1] < y0) y0 = r[1];
        if (r[4] < y0) y0 = r[4];
        if (r[1] > y1) y1 = r[1];
        if (r[4] > y1) y1 = r[4];
    }
    if (x0 < 0 || y0 < 0 || x1 >= X_ || y1 >= Y_) return -3;
    W = x1 - x0 + 1; H = y1 - y0 + 1;
    N = (size_t)W * (size_t)H * (size_t)L_;
    if (N >= (size_t)INT_MAX) return -4;
    WH = W * H;
    f = (unsigned char *)calloc(N, 1);
    vis = (unsigned char *)calloc(N, 1);
    q = (int *)malloc(N * sizeof(int));
    if (!f || !vis || !q) { free(f); free(vis); free(q); return -5; }
    for (i = 0; i < n; i++) {
        const int *r = s + 6 * (size_t)i;
        int xl = r[0], yl = r[1], zl = r[2], xh = r[3], yh = r[4], zh = r[5], t, k;
        if (xl > xh) { t = xl; xl = xh; xh = t; }
        if (yl > yh) { t = yl; yl = yh; yh = t; }
        if (zl > zh) { t = zl; zl = zh; zh = t; }
        if (zl < 0 || zh >= L_) continue;
        if (zl != zh) {
            if (xl != xh || yl != yh) continue;
            for (k = zl; k < zh; k++) f[(size_t)k * WH + (xl - x0) * H + (yl - y0)] |= 4;
        } else if (yl == yh && xl != xh) {
            for (k = xl; k < xh; k++) f[(size_t)zl * WH + (k - x0) * H + (yl - y0)] |= 1;
        } else if (xl == xh && yl != yh) {
            for (k = yl; k < yh; k++) f[(size_t)zl * WH + (xl - x0) * H + (k - y0)] |= 2;
        }
    }
    q[tail++] = pins[2] * WH + (pins[0] - x0) * H + (pins[1] - y0);
    vis[q[0]] = 1;
    while (head < tail) {
        int m = q[head++], z = m / WH, r = m - z * WH, lx = r / H, ly = r - lx * H, nb[6], c = 0, k;
        if (f[m] & 1) nb[c++] = m + H;
        if (lx > 0 && (f[m - H] & 1)) nb[c++] = m - H;
        if (f[m] & 2) nb[c++] = m + 1;
        if (ly > 0 && (f[m - 1] & 2)) nb[c++] = m - 1;
        if (f[m] & 4) nb[c++] = m + WH;
        if (z > 0 && (f[m - WH] & 4)) nb[c++] = m - WH;
        for (k = 0; k < c; k++) if (!vis[nb[k]]) { vis[nb[k]] = 1; q[tail++] = nb[k]; }
    }
    for (p = 1; p < np; p++)
        if (!vis[pins[4 * p + 2] * WH + (pins[4 * p] - x0) * H + (pins[4 * p + 1] - y0)]) { ok = 0; break; }
    free(f); free(vis); free(q);
    return ok;
}
"""

_LIB = None


def log(m):
    print(f"[rrr {time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_lib():
    """Compile the C core once per source version (atomic rename, safe for concurrent jobs) and load it."""
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.md5(_C_SRC.encode()).hexdigest()[:12]
    bdir = os.environ.get("ISPD1819_RRR_BUILD") or os.path.join(ROOT, "experiments", "ispd1819", ".rrr_build")
    os.makedirs(bdir, exist_ok=True)
    so = os.path.join(bdir, f"rrr_{h}_{platform.system()}_{platform.machine()}.so")
    if not os.path.exists(so):
        tag = f"{os.getpid()}_{int(time.time() * 1e6) % 10 ** 9}"
        src = os.path.join(bdir, f"rrr_{h}_{tag}.c")
        with open(src, "w") as fh:
            fh.write(_C_SRC)
        tmp = so + f".{tag}.tmp"
        errs = []
        for cc in (os.environ.get("CC"), "gcc", "cc", "clang"):
            if not cc:
                continue
            try:
                r = subprocess.run([cc, "-O3", "-std=c99", "-shared", "-fPIC", "-o", tmp, src],
                                   capture_output=True, text=True)
            except FileNotFoundError:
                continue
            if r.returncode == 0:
                break
            errs.append(f"{cc}: {r.stderr[-2000:]}")
        else:
            raise RuntimeError("cannot compile the RRR core:\n" + "\n".join(errs))
        os.replace(tmp, so)
        os.remove(src)
    lib = ctypes.CDLL(so)
    vp, ci, cd = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    lib.rrr_init.argtypes = [ci, ci, ci, vp, vp, vp, vp, vp, vp, ci, cd, cd, cd]
    lib.rrr_init.restype = ci
    lib.rrr_set_dr.argtypes = [ci, vp, vp, cd, cd, cd, cd, vp]
    lib.rrr_set_dr.restype = ci
    lib.rrr_set_margin_map.argtypes = [vp]
    lib.rrr_set_margin_map.restype = ci
    lib.rrr_set_params.argtypes = [cd, cd, cd, cd]
    lib.rrr_set_params.restype = None
    lib.rrr_expansions.argtypes = []
    lib.rrr_expansions.restype = ctypes.c_longlong
    lib.rrr_apply.argtypes = [vp, ci, ci, ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong)]
    lib.rrr_apply.restype = ctypes.c_longlong
    lib.rrr_hot.argtypes = [vp, vp, ci, vp]
    lib.rrr_hot.restype = None
    lib.rrr_cost.argtypes = [vp, ci]
    lib.rrr_cost.restype = cd
    lib.rrr_route.argtypes = [vp, ci, ci, ci, ci, ci, vp, ci, ctypes.POINTER(ctypes.c_double)]
    lib.rrr_route.restype = ci
    lib.rrr_connected.argtypes = [vp, ci, vp, ci]
    lib.rrr_connected.restype = ci
    _LIB = lib
    return lib


# ─────────────────────────────────────────── routes ───────────────────────────────────────────

_EMPTY = np.zeros((0, 6), dtype=np.int32)


def read_route(path):
    out = []
    for name, segs in IG.iter_route(path):
        a = np.array(segs, dtype=np.int32).reshape(-1, 6) if segs else _EMPTY
        out.append((name, np.ascontiguousarray(a)))
    return out


def write_route(names, segs, path):
    with open(path + ".part", "w") as fh:
        for name, s in zip(names, segs):
            fh.write(name + "\n(\n")
            if len(s):
                fh.write("\n".join(" ".join(map(str, r)) for r in s.tolist()))
                fh.write("\n")
            fh.write(")\n")
    os.replace(path + ".part", path)


def pin_stack_extension(segs, pins):
    """Via segments that CUGR2's pin rule adds to a route: at every pin G-cell the stack spans [lo, hi] of pins.txt
    (hi = pin layers + 2, GridGraph::selectAccessPoints) plus the layers of the vias / wire ends there."""
    span = {}
    for xl, yl, zl, xh, yh, zh in (segs.tolist() if hasattr(segs, "tolist") else segs):
        if zl != zh:
            k, a, b = (xl, yl), min(zl, zh), max(zl, zh)
            s = span.get(k)
            span[k] = (a, b) if s is None else (min(s[0], a), max(s[1], b))
        else:
            for k in ((xl, yl), (xh, yh)):
                s = span.get(k)
                span[k] = (zl, zl) if s is None else (min(s[0], zl), max(s[1], zl))
    add = []
    for x, y, lo, hi in pins:
        s = span.get((x, y))
        if s is None:
            if hi > lo:
                add.append((x, y, lo, x, y, hi))
            continue
        a, b = s
        if lo < a:
            add.append((x, y, lo, x, y, a))
        if hi > b:
            add.append((x, y, b, x, y, hi))
    return add


def restore_pin_stacks(M, nets):
    """nets [(name, segs)] -> same list with CUGR2's pin stacks added (returns (nets, added_vias))."""
    pins = {nm: p for _, nm, _, p in M["nets"]}
    out, added = [], 0
    for name, s in nets:
        ext = pin_stack_extension(s, pins.get(name, ()))
        if ext:
            added += sum(e[5] - e[2] for e in ext)
            s = np.ascontiguousarray(np.vstack([s.reshape(-1, 6), np.array(ext, dtype=np.int32)]))
        out.append((name, s))
    return out, added


# ─────────────────────────────────────────── router ───────────────────────────────────────────

def dr_weights(M, cap, dr):
    """Per-edge weight of the spare-capacity hinge: 1 + b_blk on edges within one G-cell of a (partly) blocked edge of
    the same layer (capacity < half the layer's median), + b_pin * min(1, mean pin count of the two G-cells / p0) on the
    pin-access layers (Metal2, Metal3); 0 on non-edges."""
    from scipy.ndimage import maximum_filter
    L, X, Y = cap.shape
    ew = np.zeros((L, X, Y))
    pc = np.zeros((X, Y))
    for _, _, _, p in M["nets"]:
        for x, y, lo, hi in p:
            pc[x, y] += 1
    for z in range(IG.MIN_ROUTING_LAYER, L):
        c, d = cap[z], M["dirs"][z]
        valid = np.zeros((X, Y), dtype=bool)
        if d == 0:
            valid[:X - 1, :] = True
        else:
            valid[:, :Y - 1] = True
        nz = c[valid & (c > 0)]
        med = float(np.median(nz)) if nz.size else 0.0
        near = maximum_filter((valid & (c < 0.5 * med)).astype(np.uint8), size=3) > 0
        w = 1.0 + dr["b_blk"] * near
        if z <= IG.MIN_ROUTING_LAYER + 1:
            pd = np.zeros((X, Y))
            if d == 0:
                pd[:X - 1] = (pc[:X - 1] + pc[1:]) / 2
            else:
                pd[:, :Y - 1] = (pc[:, :Y - 1] + pc[:, 1:]) / 2
            w = w + dr["b_pin"] * np.minimum(1.0, pd / dr["p0"])
        ew[z] = np.where(valid, w, 0.0)
    return np.ascontiguousarray(ew)


class Router:
    def __init__(self, M, nets, pin_rule="asrouted", dr=None):
        self.M, self.pin_rule = M, pin_rule
        L, X, Y = M["L"], M["X"], M["Y"]
        self.L, self.X, self.Y, self.m2 = L, X, Y, M["m2"]
        self.lib = lib = load_lib()
        self.cap = np.ascontiguousarray(np.maximum(np.asarray(M["cap"], dtype=np.float64), 0.0))
        self.use = np.zeros((L, X, Y), dtype=np.int32)
        self.hist = np.zeros((L, X, Y), dtype=np.float64)
        self.ex = np.ascontiguousarray(np.asarray(M["ex"], dtype=np.int64))
        self.ey = np.ascontiguousarray(np.asarray(M["ey"], dtype=np.int64))
        self.dirs = np.array([d if d in (0, 1) else -1 for d in M["dirs"]], dtype=np.int32)
        rc = lib.rrr_init(L, X, Y, self.dirs.ctypes.data, self.cap.ctypes.data, self.use.ctypes.data,
                          self.hist.ctypes.data, self.ex.ctypes.data, self.ey.ctypes.data, IG.MIN_ROUTING_LAYER,
                          IG.W_WL / M["m2"], IG.W_VIA, IG.W_OF)
        if rc:
            raise RuntimeError(f"rrr_init failed ({rc})")
        self.dr = dr
        self.key = "score_proxy" if dr else "score_dgr"
        if dr:                     # DR-aware mode: CUGR2 via demand + via-demand overflow + spare-capacity hinge
            self.vd = np.zeros((L, X, Y), dtype=np.float64)
            self.ew = dr_weights(M, self.cap, dr)
            self.minlen = np.zeros(64)
            self.minlen[:L] = np.asarray(M["minlen"][:L], dtype=np.float64)
            lib.rrr_set_dr(1, self.vd.ctypes.data, self.ew.ctypes.data, dr["m"], dr["wm"], dr["w1"], IG.VIA_MULTIPLIER,
                           self.minlen.ctypes.data)
            self.marg = None
            mp = dr.get("adm_map")
            if mp is not None:            # per-edge margin map (ispd1819_rrr_adm.py)
                mg = np.load(mp)["marg"] if isinstance(mp, str) else np.asarray(mp)
                if mg.shape != (L, X, Y):
                    raise ValueError(f"margin map {mg.shape} != model {(L, X, Y)}")
                self.marg = np.ascontiguousarray(mg, dtype=np.float64)
                lib.rrr_set_margin_map(self.marg.ctypes.data)
        lens = np.concatenate([self.ex, self.ey]) if len(self.ex) + len(self.ey) else np.array([1])
        self.unit = IG.W_WL * float(np.median(lens)) / M["m2"]          # cost of one median G-cell step
        self.names = [n for n, _ in nets]
        self.segs = [s for _, s in nets]
        pins = {nm: p for _, nm, _, p in M["nets"]}
        self.pins, bb = [], []
        for nm in self.names:
            p = pins.get(nm, [])
            if pin_rule == "cugr2":
                a = np.array([(x, y, lo, max(lo, hi)) for x, y, lo, hi in p], dtype=np.int32).reshape(-1, 4)
            else:
                a = np.array([(x, y, lo, lo) for x, y, lo, hi in p], dtype=np.int32).reshape(-1, 4)
            self.pins.append(np.ascontiguousarray(a))
            bb.append((a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()) if len(a) else (0, 0, -1, -1))
        self.bb = np.array(bb, dtype=np.int64).reshape(-1, 4)
        self.hpwl = (self.bb[:, 2] - self.bb[:, 0]) + (self.bb[:, 3] - self.bb[:, 1])
        self.routable = np.array([len(p) > 1 or (len(p) == 1 and p[0, 3] > p[0, 2]) for p in self.pins], dtype=bool)
        self.maxout = 1 << 16
        self.out = np.empty((self.maxout, 6), dtype=np.int32)
        self._c = ctypes.c_double()
        self._v, self._b = ctypes.c_longlong(), ctypes.c_longlong()
        self.wl_dbu = self.vias = self.bad = 0
        for s in self.segs:
            self._apply(s, +1)
        self.reroutes = np.zeros(len(self.segs), dtype=np.int32)
        self.fails = np.zeros(len(self.segs), dtype=np.int32)      # reroutes that still sat on overflow

    # -- low level --
    def _apply(self, s, sign):
        wl = self.lib.rrr_apply(s.ctypes.data, len(s), sign, ctypes.byref(self._v), ctypes.byref(self._b))
        self.wl_dbu += wl
        self.vias += self._v.value
        self.bad += sign * self._b.value

    def rip(self, i):
        self._apply(self.segs[i], -1)

    def commit(self, i, s):
        self._apply(s, +1)
        self.segs[i] = s

    def route_net(self, i, margin, cover_route=True):
        """Route net i inside its pin bounding box grown by margin; with cover_route the window also contains the
        net's current route (so a detour the old route found, e.g. CUGR2's way around a macro, stays reachable)."""
        p = self.pins[i]
        x0, y0, x1, y1 = (int(v) for v in self.bb[i])
        x0, y0, x1, y1 = x0 - margin, y0 - margin, x1 + margin, y1 + margin
        s = self.segs[i]
        if cover_route and len(s):
            x0, y0 = min(x0, int(min(s[:, 0].min(), s[:, 3].min()))), min(y0, int(min(s[:, 1].min(), s[:, 4].min())))
            x1, y1 = max(x1, int(max(s[:, 0].max(), s[:, 3].max()))), max(y1, int(max(s[:, 1].max(), s[:, 4].max())))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(self.X - 1, x1), min(self.Y - 1, y1)
        while True:
            n = self.lib.rrr_route(p.ctypes.data, len(p), x0, y0, x1, y1, self.out.ctypes.data, self.maxout,
                                   ctypes.byref(self._c))
            if n == -1:
                self.maxout *= 4
                self.out = np.empty((self.maxout, 6), dtype=np.int32)
                continue
            if n < 0:
                raise RuntimeError(f"rrr_route failed ({n}) for net {self.names[i]}")
            return np.ascontiguousarray(self.out[:n].copy()), self._c.value

    def cost(self, s):
        return self.lib.rrr_cost(s.ctypes.data, len(s))

    def connected(self, i, s=None):
        s = self.segs[i] if s is None else s
        p = self.pins[i]
        r = self.lib.rrr_connected(s.ctypes.data, len(s), p.ctypes.data, len(p))
        if r < 0:
            raise RuntimeError(f"rrr_connected failed ({r}) for net {self.names[i]}")
        return bool(r)

    def opens(self):
        return [i for i in range(len(self.segs)) if len(self.pins[i]) > 1 and not self.connected(i)]

    def net_hot(self, s):
        """number of overflowed edges (current usage, the net included) under route s"""
        off = np.array([0, len(s)], dtype=np.int64)
        out = np.zeros(1, dtype=np.int32)
        if len(s):
            self.lib.rrr_hot(s.ctypes.data, off.ctypes.data, 1, out.ctypes.data)
        return int(out[0])

    def hot_counts(self):
        n = len(self.segs)
        lens = np.fromiter((len(s) for s in self.segs), dtype=np.int64, count=n)
        off = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(lens, out=off[1:])
        flat = np.ascontiguousarray(np.concatenate(self.segs)) if off[-1] else np.zeros((1, 6), dtype=np.int32)
        out = np.zeros(n, dtype=np.int32)
        self.lib.rrr_hot(flat.ctypes.data, off.ctypes.data, n, out.ctypes.data)
        return out

    def overflow_map(self):
        u, c = self.use, self.cap
        of = np.where((u > 0) & (u > c), u - c, 0.0)
        of[:IG.MIN_ROUTING_LAYER] = 0.0
        return of

    def metrics(self):
        of = self.overflow_map()
        ofx = float(of.sum())
        wl = int(self.wl_dbu // self.m2)
        r = dict(wirelength=wl, vias=int(self.vias), overflow=int(ofx), overflow_exact=round(ofx, 4),
                 overflow_edges=int((of > 0).sum()), max_edge_overflow=round(float(of.max()), 4) if of.size else 0.0,
                 wl_dbu=int(self.wl_dbu), bad_segments=int(self.bad))
        r["score_dgr"] = IG.W_OF * r["overflow"] + IG.W_VIA * r["vias"] + IG.W_WL * r["wirelength"]
        r["score_exact"] = IG.W_OF * ofx + IG.W_VIA * r["vias"] + IG.W_WL * self.wl_dbu / self.m2
        if self.dr:
            r.update(self.dr_terms())
            r["score_proxy"] = r["score_dgr"] + self.dr["w1"] * r["via_demand_overflow"] + \
                self.dr["wm"] * r["margin_excess_weighted"]
            r["score_proxy_exact"] = r["score_exact"] + self.dr["w1"] * r["via_demand_overflow"] + \
                self.dr["wm"] * r["margin_excess_weighted"]
        return r

    def dr_terms(self, margins=None):
        """DR terms of the current usage: overflow with CUGR2 via demand, the part of it due to via demand, and the
        EW-weighted demand above (1 - m) * capacity (for the router's m, plus any extra margins)."""
        u = self.use.astype(np.float64)
        dd = u + self.vd
        a = np.maximum(dd - self.cap, 0.0)
        b = np.maximum(u - self.cap, 0.0)
        a[:IG.MIN_ROUTING_LAYER] = 0.0
        b[:IG.MIN_ROUTING_LAYER] = 0.0
        out = dict(overflow_with_via_demand=float(a.sum()), via_demand_overflow=float((a - b).sum()),
                   overflow_edges_with_via_demand=int((a > 1e-9).sum()))
        for m in sorted(set([self.dr["m"]] + list(margins or []))):
            mm = self.marg if (m == self.dr["m"] and getattr(self, "marg", None) is not None) else m
            h = np.maximum(dd - (1.0 - mm) * self.cap, 0.0)
            h[:IG.MIN_ROUTING_LAYER] = 0.0
            k = "margin_excess_weighted" if m == self.dr["m"] else f"margin_excess_weighted_m{m:g}"
            out[k] = float((self.ew * h).sum())
            if m != self.dr["m"]:
                continue
            out["edges_above_margin"] = int((h > 1e-9).sum())
        return out

    def restore(self, best):
        for i, s in enumerate(best):
            if s is not self.segs[i]:
                self.rip(i)
                self.commit(i, s)

    # -- negotiation --
    def negotiate(self, budget, max_iters=100, patience=6, margin0=10, margin_factor=4, margin_max=0, hist=1.0,
                  ripup="one", t_start=None):
        """margin of net i = margin0 * margin_factor ** (times its new route still sat on an overflowed edge), up to
        margin_max (0 = whole chip): nets that must detour around a blocked region get the room to do it."""
        if margin_max <= 0:
            margin_max = max(self.X, self.Y)
        t0 = time.time() if t_start is None else t_start
        best = self.metrics()
        best_segs, best_it = list(self.segs), 0
        hist_log, stall, it = [], 0, 0
        self.lib.rrr_set_params(1.0, 1.0, IG.W_OF, IG.W_VIA)
        log(("DR-aware (CUGR2 via demand, margin %.2f, wm %g, w1 %g); " % (self.dr["m"], self.dr["wm"], self.dr["w1"])
             if self.dr else "") + f"negotiation start: OF {best['overflow']} ({best['overflow_edges']} edges) WL {best['wirelength']:,} "
            f"vias {best['vias']:,} score {best['score_dgr']:,.1f}; unit {self.unit:.3f}, budget {budget:.0f}s")
        timed_out = False
        while it < max_iters:
            it += 1
            t1 = time.time()
            hc = self.hot_counts()
            hot = np.nonzero((hc > 0) & self.routable)[0]
            if len(hot) == 0:
                log("no net touches an overflowed edge")
                break
            order = hot[np.lexsort((hot, self.hpwl[hot]))]
            e0 = self.lib.rrr_expansions()
            done = 0
            if ripup == "all":
                for i in order:
                    self.rip(i)
            for k, i in enumerate(order):
                if ripup != "all":
                    self.rip(i)
                m = int(min(margin_max, margin0 * float(margin_factor) ** min(int(self.fails[i]), 12)))
                new, _ = self.route_net(i, m)
                self.commit(i, new)
                self.reroutes[i] += 1
                if self.net_hot(new):
                    self.fails[i] += 1
                done += 1
                if time.time() - t0 > budget:
                    timed_out = True
                    if ripup == "all":
                        for j in order[k + 1:]:
                            self._apply(self.segs[j], +1)        # put back the routes not rerouted yet
                    break
            of = self.overflow_map()
            if self.dr:
                of = np.maximum(self.use + self.vd - self.cap, 0.0)
                of[:IG.MIN_ROUTING_LAYER] = 0.0
            ov = of > 0
            self.hist[ov] += hist * self.unit * of[ov]
            m_ = self.metrics()
            rec = dict(it=it, hot_nets=int(len(hot)), rerouted=done, overflow=m_["overflow"],
                       overflow_edges=m_["overflow_edges"], wirelength=m_["wirelength"], vias=m_["vias"],
                       score=m_["score_dgr"], s=round(time.time() - t1, 1),
                       expansions=int(self.lib.rrr_expansions() - e0))
            hist_log.append(rec)
            better = m_[self.key] < best[self.key]
            if better:
                best, best_segs, best_it, stall = m_, list(self.segs), it, 0
            else:
                stall += 1
            log(f"it {it}: {len(hot)} hot nets, rerouted {done} in {rec['s']}s | OF {m_['overflow']} "
                f"({m_['overflow_edges']} edges) WL {m_['wirelength']:,} vias {m_['vias']:,} score "
                f"{m_['score_dgr']:,.1f}" + (f" proxy {m_['score_proxy']:,.1f}" if self.dr else "") +
                f" {'*' if better else ''} | best {best[self.key]:,.1f} (it {best_it})")
            if timed_out:
                log("time budget spent")
                break
            if stall >= patience:
                log(f"no improvement for {patience} iterations")
                break
        self.restore(best_segs)
        self.lib.rrr_set_params(1.0, 1.0, IG.W_OF, IG.W_VIA)
        return dict(iterations=hist_log, best_iteration=best_it, timed_out=timed_out, metrics=self.metrics())

    # -- exact keep-if-better pass --
    def polish(self, idx, budget, margin=3, t_start=None):
        t0 = time.time() if t_start is None else t_start
        self.lib.rrr_set_params(1.0, 0.0, IG.W_OF, IG.W_VIA)
        st = dict(tried=0, accepted=0, forced_open=0, predicted_gain=0.0, timed_out=False)
        for i in idx:
            if time.time() - t0 > budget:
                st["timed_out"] = True
                break
            if not self.routable[i]:
                continue
            st["tried"] += 1
            old = self.segs[i]
            self.rip(i)
            c_old = self.cost(old)
            new, c_new = self.route_net(i, margin)
            if self.dr:                      # the router's own sum ignores the net's self-interaction: re-price exactly
                c_new = self.cost(new)
            if c_new < c_old - 1e-7:
                self.commit(i, new)
                st["accepted"] += 1
                st["predicted_gain"] += c_old - c_new
            elif len(self.pins[i]) > 1 and not self.connected(i, old):
                self.commit(i, new)
                st["forced_open"] += 1
                st["predicted_gain"] += c_old - c_new
            else:
                self.commit(i, old)
        self.lib.rrr_set_params(1.0, 1.0, IG.W_OF, IG.W_VIA)
        st["predicted_gain"] = round(st["predicted_gain"], 3)
        return st


# ─────────────────────────────────────────── commands ───────────────────────────────────────────

def cmd_rrr(a):
    t0 = time.time()
    M = IG.load_model(a.model)
    nets = read_route(a.route)
    log(f"{a.route}: {len(nets)} nets, pin rule {a.pin_rule}")
    added = 0
    if a.pin_rule == "cugr2":
        nets, added = restore_pin_stacks(M, nets)
        log(f"CUGR2 pin stacks restored on the input: +{added} vias")
    dr = dr_args(a)
    R = Router(M, nets, a.pin_rule, dr)
    start = R.metrics()
    opens0 = R.opens()
    res = dict(input=a.route, pin_rule=a.pin_rule, dr=dr, input_stack_vias_added=added, start=start,
               opens_start=len(opens0), opens_start_nets=[R.names[i] for i in opens0[:20]])
    log(f"start: {json.dumps(start)}; {len(opens0)} open nets")
    neg = None
    if (start["overflow_exact"] > 0 or (dr and start["overflow_with_via_demand"] > 1e-9)) and a.budget > 0:
        neg = R.negotiate(a.budget, max_iters=a.max_iters, patience=a.patience, margin0=a.margin,
                          margin_factor=a.margin_factor, margin_max=a.margin_max, hist=a.hist, ripup=a.ripup)
        res["negotiation"] = neg
    if a.polish != "none" and a.polish_budget > 0:
        changed = np.nonzero(R.reroutes > 0)[0]
        if a.polish == "changed":
            idx = list(changed) + [i for i in opens0 if R.reroutes[i] == 0]
        else:
            nv = np.fromiter((int(np.abs(s[:, 5] - s[:, 2]).sum()) if len(s) else 0 for s in R.segs),
                             dtype=np.int64, count=len(R.segs))
            rest = np.nonzero(R.reroutes == 0)[0]
            rest = rest[np.argsort(-nv[rest], kind="stable")]
            o0 = set(opens0)
            idx = list(opens0) + [i for i in changed if i not in o0] + [i for i in rest if i not in o0]
        t1 = time.time()
        before = R.metrics()
        passes = []
        for ps in range(max(1, a.polish_passes)):
            st = R.polish(idx, a.polish_budget, margin=a.polish_margin, t_start=t1)
            st["pass"] = ps + 1
            passes.append(st)
            log(f"polish pass {ps + 1}: {json.dumps(st)}")
            if st["timed_out"] or st["accepted"] + st["forced_open"] == 0:
                break
        after = R.metrics()
        st = dict(tried=sum(q["tried"] for q in passes), accepted=sum(q["accepted"] for q in passes),
                  forced_open=sum(q["forced_open"] for q in passes),
                  predicted_gain=round(sum(q["predicted_gain"] for q in passes), 3), passes=passes,
                  s=round(time.time() - t1, 1), before=before[R.key], after=after[R.key],
                  exact_before=round(before["score_exact"], 3), exact_after=round(after["score_exact"], 3))
        res["polish"] = st
        log(f"polish: {json.dumps({k: v for k, v in st.items() if k != 'passes'})}")
    final = R.metrics()
    opens1 = R.opens()
    res.update(final=final, opens_final=len(opens1), runtime_s=round(time.time() - t0, 1),
               nets_changed=int(sum(1 for i, s in enumerate(R.segs) if s is not nets[i][1])))
    if final[R.key] > start[R.key] or len(opens1) > len(opens0):     # never worse than the input
        log("result not better than the input: writing the input route")
        R.restore([s for _, s in nets])
        res["kept_input"] = True
        res["final"] = R.metrics()
    write_route(R.names, R.segs, a.out)
    log(f"final: {json.dumps(res['final'])}; open nets {res['opens_final']}; {res['runtime_s']}s")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
    return 0


def cmd_pinrule(a):
    M = IG.load_model(a.model)
    nets = read_route(a.route)
    nets2, added = restore_pin_stacks(M, nets)
    U = IG.Usage(M)
    for _, s in nets2:
        for r in s.tolist():
            U.add(IG.norm_seg(tuple(r)))
    res = IG.metrics(M, U)
    res.update(route=a.route, pin_stack_vias_added=int(added), rule="CUGR2 pin stacks [lo, lo+2] restored")
    if a.out:
        write_route([n for n, _ in nets2], [s for _, s in nets2], a.out)
    print(json.dumps(res))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
    return 0


def dr_args(a):
    if not getattr(a, "dr", False):
        return None
    d = dict(m=a.dr_margin, wm=a.dr_wm, w1=a.dr_w1, b_blk=a.dr_blk, b_pin=a.dr_pin, p0=a.dr_p0)
    if getattr(a, "adm_map", None):
        d["adm_map"] = os.path.abspath(a.adm_map)
    return d


def cmd_drscore(a):
    """plain DGR metrics + DR-proxy terms of a route (scored as given), optionally + the official evaluator's opens"""
    a.dr = True
    M = IG.load_model(a.model)
    R = Router(M, read_route(a.route), "asrouted", dr_args(a))
    res = R.metrics()
    res.update(R.dr_terms(margins=[0.0, 0.1, 0.2]))
    res.update(route=a.route, dr=R.dr)
    if a.evaluator:
        chip = [f for f in os.listdir(a.model) if f.endswith(".cap")][0][:-4]
        res.update(IG.run_evaluator(a.evaluator, os.path.join(a.model, chip + ".cap"), os.path.join(a.model, chip + ".net"),
                                    a.route))
    print(json.dumps(res))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
    return 0


def adm_margin_map(M, dem, prm):
    """Congestion-adaptive local margin (ispd1819_rrr_adm.py). For every routing edge e on layer z:
         rho_e = mean of demand / capacity of the FIRST route (CUGR2 demand: wires + via demand) over the valid edges of
                 layer z in the win x win G-cell window centred on e (capacity > 0 only),
         pi_e  = mean over the same window of the edge pin density (mean pin count of the two G-cells; pins = distinct
                 (net, G-cell) pairs of the model), used on the pin-access layers only (Metal2, Metal3),
         s_u = clip((rho_e - u_lo) / (u_hi - u_lo), 0, 1),  s_p = clip((pi_e - p_lo) / (p_hi - p_lo), 0, 1),
         s_e = s_u (rule util) | s_p (rule pin) | max(s_u, s_p) (rule max) | s_u * s_p (rule and), on the layers in
               prm["layers"] only (default Metal2, Metal3 = z 1, 2: the pin-access layers); s_e = 0 on the other layers,
         margin_e = m_lo + (m_hi - m_lo) * s_e.
       Rule cap (first-route-level cap on pin-dense edges): margin_e = m_lo + (m_cap_e - m_lo) * s_p with
         m_cap_e = clip(1 - demand_e / capacity_e of the FIRST route, m_lo, m_hi), i.e. on the chosen layers and pin-dense edges
         the hinge starts at min((1 - m_lo) * capacity, the first route's own demand): the reroute may not put more demand there
         than the first route had (it moves that wire to another layer instead); win = 1 gives the edge's own pin density.
       Rule capup (cap only where the layer that would take the wire has room): as cap, with s_e = s_p * s_room,
         s_room = clip((u_hi - rho_up) / (u_hi - u_lo), 0, 1), rho_up = the first route's regional utilisation (uwin x uwin
         window) of the next layer with the same preferred direction (Metal4 for Metal2, Metal5 for Metal3; none = no room).
    Returns (marg[L, X, Y], summary)."""
    from scipy.ndimage import uniform_filter
    L, X, Y = M["L"], M["X"], M["Y"]
    cap = np.maximum(np.asarray(M["cap"], dtype=np.float64), 0.0)
    pc = np.zeros((X, Y))
    for _, _, _, p in M["nets"]:
        for x, y in {(int(q[0]), int(q[1])) for q in p}:
            pc[x, y] += 1
    marg = np.full((L, X, Y), float(prm["m_lo"]))
    w = int(prm["win"])
    uw = int(prm.get("uwin") or w)
    summ = dict(rule=prm, layers={})
    rho_all = {}
    for z in range(IG.MIN_ROUTING_LAYER, L):             # regional utilisation per layer (window uw), for rule capup
        c = cap[z]
        vf = (c > 0).astype(np.float64)
        r = np.where(c > 0, dem[z] / np.maximum(c, 1e-9), 0.0)
        den = uniform_filter(vf, size=uw, mode="constant")
        rho_all[z] = np.where(den > 1e-12, uniform_filter(r * vf, size=uw, mode="constant") / np.maximum(den, 1e-12), 0.0)
    for z in range(IG.MIN_ROUTING_LAYER, L):
        c = cap[z]
        valid = c > 0
        r = np.where(valid, dem[z] / np.maximum(c, 1e-9), 0.0)
        vf = valid.astype(np.float64)
        den = uniform_filter(vf, size=w, mode="constant")
        rho = np.where(den > 1e-12, uniform_filter(r * vf, size=w, mode="constant") / np.maximum(den, 1e-12), 0.0)
        pd = np.zeros((X, Y))
        if M["dirs"][z] == 0:
            pd[:X - 1] = (pc[:X - 1] + pc[1:]) / 2
        else:
            pd[:, :Y - 1] = (pc[:, :Y - 1] + pc[:, 1:]) / 2
        pin_layer = z in set(int(v) for v in prm["layers"])
        pi = np.where(den > 1e-12, uniform_filter(pd * vf, size=w, mode="constant") / np.maximum(den, 1e-12), 0.0)
        s_u = np.clip((rho - prm["u_lo"]) / max(prm["u_hi"] - prm["u_lo"], 1e-9), 0.0, 1.0)
        s_p = np.clip((pi - prm["p_lo"]) / max(prm["p_hi"] - prm["p_lo"], 1e-9), 0.0, 1.0) if pin_layer else np.zeros((X, Y))
        rule = prm["rule"]
        if rule == "util":
            sc = s_u
        elif rule == "pin":
            sc = s_p
        elif rule == "max":
            sc = np.maximum(s_u, s_p)
        elif rule == "and":
            sc = s_u * s_p
        elif rule == "cap":
            sc = s_p
        elif rule == "capup":
            zu = z + 2 if z + 2 < L else None
            rho_up = rho_all[zu] if zu is not None else np.ones((X, Y))
            s_room = np.clip((prm["u_hi"] - rho_up) / max(prm["u_hi"] - prm["u_lo"], 1e-9), 0.0, 1.0)
            sc = s_p * s_room
        else:
            raise ValueError(f"unknown rule {rule}")
        if not pin_layer:
            sc = np.zeros((X, Y))
        if rule in ("cap", "capup"):
            target = np.clip(1.0 - r, prm["m_lo"], prm["m_hi"])          # r = first-route demand / capacity (edge level)
        else:
            target = prm["m_hi"]
        mz = prm["m_lo"] + (target - prm["m_lo"]) * sc
        marg[z] = np.where(valid, mz, prm["m_lo"])
        v = marg[z][valid]
        summ["layers"][int(z)] = dict(edges=int(valid.sum()), mean_margin=round(float(v.mean()), 4) if v.size else None,
                                      frac_at_hi=round(float((v >= prm["m_hi"] - 1e-9).mean()), 4) if v.size else None,
                                      frac_ge_040=round(float((v >= 0.4 - 1e-9).mean()), 4) if v.size else None,
                                      frac_above_lo=round(float((v > prm["m_lo"] + 1e-9).mean()), 4) if v.size else None,
                                      mean_rho=round(float(rho[valid].mean()), 4) if v.size else None,
                                      mean_pi=round(float(pi[valid].mean()), 4) if v.size else None)
    allv = np.concatenate([marg[z][cap[z] > 0] for z in range(IG.MIN_ROUTING_LAYER, L)])
    summ.update(mean_margin=round(float(allv.mean()), 4), frac_above_lo=round(float((allv > prm["m_lo"] + 1e-9).mean()), 4),
                frac_at_hi=round(float((allv >= prm["m_hi"] - 1e-9).mean()), 4))
    return marg, summ


def adm_params(a):
    return dict(rule=a.adm_rule, m_lo=a.adm_lo, m_hi=a.adm_hi, u_lo=a.adm_u_lo, u_hi=a.adm_u_hi, p_lo=a.adm_p_lo,
                p_hi=a.adm_p_hi, win=a.adm_win, uwin=a.adm_uwin, layers=[int(v) for v in a.adm_layers.split(",") if v != ""])


def cmd_admmap(a):
    """margin map from a route (the first route, s0) -> npz (marg float32 [L, X, Y]) + json summary"""
    M = IG.load_model(a.model)
    prm = adm_params(a)
    if a.adm_from_pred:                      # Arm C hook: a predicted utilisation map replaces the measured one
        dem = np.load(a.adm_from_pred)["util"] * np.maximum(np.asarray(M["cap"], dtype=np.float64), 0.0)
        src = "predicted: " + os.path.abspath(a.adm_from_pred)
    else:
        dem = IG.cugr2_demand(M, a.route)
        src = "measured: CUGR2 demand of " + os.path.abspath(a.route)
    marg, summ = adm_margin_map(M, dem, prm)
    summ["source"] = src
    np.savez_compressed(a.out, marg=marg.astype(np.float32))
    summ["out"] = os.path.abspath(a.out)
    print(json.dumps(summ))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(summ, fh, indent=1)
    return 0


def cmd_pick(files):
    best = None
    for f in files:
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if best is None or d["score_dgr"] < best[0]:
            best = (d["score_dgr"], f)
    print(best[1] if best else "")
    return 0


# ─────────────────────────────────────────── self test ───────────────────────────────────────────

def _synthetic_model(X, Y, cap_fn, nets, L=5, m2=200, seed=0):
    """In-memory model in ispd1819_to_igr.load_model's layout (Metal1 H, then alternating), G-cells 3000 DBU."""
    dirs = [z % 2 for z in range(L)]                       # 0 H, 1 V, 0 H, ...
    ex = np.full(X - 1, 3000, dtype=np.int64)
    ey = np.full(Y - 1, 3000, dtype=np.int64)
    ex[-1] = 2000                                          # a narrow last G-cell, as in the real chips
    cap = np.zeros((L, X, Y))
    rng = np.random.RandomState(seed)
    for z in range(1, L):
        cap[z] = cap_fn(z, rng)
        if dirs[z] == 0:
            cap[z, X - 1, :] = 0.0
        else:
            cap[z, :, Y - 1] = 0.0
    M = dict(X=X, Y=Y, L=L, m2=m2, pitch=[m2] * L, short=[1.0] * L, minlen=[400.0] * L, dirs=dirs, cap=cap,
             ex=ex, ey=ey, nets=nets, names=[f"Metal{z + 1}" for z in range(L)],
             gx=list(range(0, 3000 * X, 3000)), gy=list(range(0, 3000 * Y, 3000)))
    M["px"] = np.concatenate([[0], np.cumsum(ex)]).astype(np.int64)
    M["py"] = np.concatenate([[0], np.cumsum(ey)]).astype(np.int64)
    return M


def _ref_dijkstra(R, pa, pb, drf_override=None):
    """Python reference: cheapest path from pin a's stack to any node of pin b's stack, same graph and costs."""
    import heapq
    L, X, Y = R.L, R.X, R.Y
    wlw = IG.W_WL / R.m2

    def drf(z, x, y, u, v):
        c, m = R.cap[z, x, y], R.dr["m"]
        return R.dr["w1"] * (max(0.0, u + v - c) - max(0.0, u - c)) + \
            R.dr["wm"] * R.ew[z, x, y] * max(0.0, u + v - (1 - m) * c)

    if drf_override is not None:
        drf = drf_override

    def ec(z, x, y, d):
        u, c = R.use[z, x, y], R.cap[z, x, y]
        o = min(1.0, max(0.0, u + 1.0 - c))
        e = wlw * (R.ex[x] if d == 0 else R.ey[y]) + IG.W_OF * o + R.hist[z, x, y]
        if R.dr:
            e += drf(z, x, y, u + 1.0, R.vd[z, x, y]) - drf(z, x, y, u, R.vd[z, x, y])
        return e

    def vc(z, x, y):
        c = IG.W_VIA
        if not R.dr:
            return c
        for l in (z, z + 1):
            if l < IG.MIN_ROUTING_LAYER or l >= L:
                continue
            if R.dirs[l] == 0:
                ed = [((l, x - 1, y), R.ex[x - 1]) if x > 0 else None, ((l, x, y), R.ex[x]) if x < X - 1 else None]
            else:
                ed = [((l, x, y - 1), R.ey[y - 1]) if y > 0 else None, ((l, x, y), R.ey[y]) if y < Y - 1 else None]
            tot = sum(e[1] for e in ed if e)
            if tot <= 0:
                continue
            dm = R.minlen[l] / tot * IG.VIA_MULTIPLIER
            for e in ed:
                if e:
                    (zz, xx, yy) = e[0]
                    c += drf(zz, xx, yy, R.use[e[0]], R.vd[e[0]] + dm) - drf(zz, xx, yy, R.use[e[0]], R.vd[e[0]])
        return c

    pcell = {(pa[0], pa[1]): pa, (pb[0], pb[1]): pb}
    dist, pq = {}, []
    for z in range(pa[2], pa[3] + 1):
        dist[(z, pa[0], pa[1])] = 0.0
        heapq.heappush(pq, (0.0, (z, pa[0], pa[1])))
    done = set()
    while pq:
        d, (z, x, y) = heapq.heappop(pq)
        if (z, x, y) in done:
            continue
        done.add((z, x, y))
        if (x, y) == (pb[0], pb[1]) and pb[2] <= z <= pb[3]:
            return d
        nb = []
        if z >= IG.MIN_ROUTING_LAYER:
            if R.dirs[z] == 0:
                if x + 1 < X:
                    nb.append(((z, x + 1, y), ec(z, x, y, 0)))
                if x > 0:
                    nb.append(((z, x - 1, y), ec(z, x - 1, y, 0)))
            else:
                if y + 1 < Y:
                    nb.append(((z, x, y + 1), ec(z, x, y, 1)))
                if y > 0:
                    nb.append(((z, x, y - 1), ec(z, x, y - 1, 1)))
        if z + 1 < L:
            nb.append(((z + 1, x, y), vc(z, x, y)))
        p = pcell.get((x, y))
        if z >= 1 and (z - 1 >= IG.MIN_ROUTING_LAYER or (p is not None and z - 1 >= p[2])):
            nb.append(((z - 1, x, y), vc(z - 1, x, y)))
        for k, c in nb:
            nd = d + c
            if nd < dist.get(k, 1e300) - 1e-12:
                dist[k] = nd
                heapq.heappush(pq, (nd, k))
    return None


def _ref_dijkstra_map(R, pa, pb):
    """_ref_dijkstra with the per-edge margin map R.marg in the hinge"""
    def drf_map(z, x, y, u, v):
        c, m = R.cap[z, x, y], R.marg[z, x, y]
        return R.dr["w1"] * (max(0.0, u + v - c) - max(0.0, u - c)) + \
            R.dr["wm"] * R.ew[z, x, y] * max(0.0, u + v - (1 - m) * c)
    return _ref_dijkstra(R, pa, pb, drf_override=drf_map)


def self_test():
    ok = True
    rng = np.random.RandomState(7)
    t0 = time.time()
    # 1. router optimality on 2-pin nets vs a Python Dijkstra (random usage / capacity / history), both pin rules
    X, Y = 14, 11
    nets = [(i, f"t{i}", 2, [(int(rng.randint(X)), int(rng.randint(Y)), 0, 2),
                              (int(rng.randint(X)), int(rng.randint(Y)), int(rng.choice([0, 0, 1, 2])), 2)])
            for i in range(30)]
    nets = [n for n in nets if (n[3][0][0], n[3][0][1]) != (n[3][1][0], n[3][1][1])]
    nets = [(i, nm, k, [p[0], (p[1][0], p[1][1], p[1][2], max(p[1][2], p[1][3]))]) for i, nm, k, p in nets]
    M = _synthetic_model(X, Y, lambda z, r: np.round(r.uniform(0, 3, (X, Y)), 2), nets)
    c1 = True
    worst = 0.0
    for rule in ("asrouted", "cugr2"):
        R = Router(M, [(nm, _EMPTY) for _, nm, _, _ in nets], rule)
        R.use[1:] = rng.randint(0, 4, R.use[1:].shape).astype(np.int32)
        R.hist[1:] = rng.uniform(0, 5, R.hist[1:].shape)
        for i in range(len(nets)):
            pa, pb = R.pins[i]
            s, c = R.route_net(i, 100)
            ref = _ref_dijkstra(R, pa, pb)
            stack = IG.W_VIA * ((pa[3] - pa[2]) + (pb[3] - pb[2]))
            c_check = R.cost(s)
            conn = R.connected(i, s)
            err = max(abs(c - (ref + stack)), abs(c - c_check))
            worst = max(worst, err)
            c1 &= err < 1e-6 and conn
    print(f"  A* = Python Dijkstra on 2-pin nets (+ fixed pin stacks), reported cost = exact cost of the written "
          f"route, connected; both pin rules: {c1} (max err {worst:.2e})")
    ok &= c1

    # 2. negotiation: 8 nets forced through one Metal3 row (cap 1) -> zero-overflow solution exists
    X, Y = 18, 16
    nets, routes = [], []
    for k in range(8):
        ya, yb = 2 + k, 13 - k
        nets.append((k, f"n{k}", 2, [(1, ya, 0, 2), (16, yb, 0, 2)]))
        # route: up at (1, ya) to Metal2 (V) to row 8, Metal3 (H) to x = 16, Metal2 to yb, down
        r = [(1, ya, 0, 1, ya, 1), (1, min(ya, 8), 1, 1, max(ya, 8), 1), (1, 8, 1, 1, 8, 2), (1, 8, 2, 16, 8, 2),
             (16, 8, 1, 16, 8, 2), (16, min(yb, 8), 1, 16, max(yb, 8), 1), (16, yb, 0, 16, yb, 1)]
        routes.append((f"n{k}", np.array([s for s in r if s[:3] != s[3:] or s[2] != s[5]], dtype=np.int32)))
    nets.append((8, "n8", 3, [(3, 3, 0, 2), (12, 5, 0, 2), (7, 12, 0, 2)]))
    routes.append(("n8", np.array([(3, 3, 0, 3, 3, 2), (3, 3, 2, 12, 3, 2), (12, 3, 1, 12, 3, 2), (12, 3, 1, 12, 5, 1),
                                   (12, 5, 0, 12, 5, 1), (7, 3, 1, 7, 3, 2), (7, 3, 1, 7, 12, 1),
                                   (7, 12, 0, 7, 12, 1)], dtype=np.int32)))
    M = _synthetic_model(X, Y, lambda z, r: np.ones((X, Y)), nets)
    d = tempfile.mkdtemp(prefix="rrr_")
    write_route([n for n, _ in routes], [s for _, s in routes], os.path.join(d, "in.route"))
    s_in = IG.score_route(M, os.path.join(d, "in.route"))
    R = Router(M, read_route(os.path.join(d, "in.route")), "asrouted")
    m_in = R.metrics()
    c2a = all(m_in[k] == s_in[k] for k in ("wirelength", "vias", "overflow", "overflow_edges")) and len(R.opens()) == 0
    neg = R.negotiate(60, patience=4, margin0=4, margin_factor=4)
    pol = R.polish(range(len(R.segs)), 60, margin=4)
    write_route(R.names, R.segs, os.path.join(d, "out.route"))
    s_out = IG.score_route(M, os.path.join(d, "out.route"))
    m_out = R.metrics()
    c2b = all(m_out[k] == s_out[k] for k in ("wirelength", "vias", "overflow", "overflow_edges"))
    c2 = c2a and c2b and m_in["overflow"] > 50 and m_out["overflow"] == 0 and len(R.opens()) == 0 \
        and m_out["score_dgr"] < m_in["score_dgr"]
    print(f"  negotiation on a forced Metal3 bottleneck: OF {m_in['overflow']} -> {m_out['overflow']}, score "
          f"{m_in['score_dgr']:,.1f} -> {m_out['score_dgr']:,.1f}, {len(neg['iterations'])} iterations, all nets "
          f"connected, metrics == ispd1819_to_igr.score_route of the written routes (in and out): {c2}")
    ok &= c2
    ev = os.environ.get("ISPD24_EVALUATOR")
    if ev and os.path.exists(ev):
        IG.write_cap(M, os.path.join(d, "s.cap"), w_of=IG.W_OF)
        IG.write_net(M, os.path.join(d, "s.net"))
        e = IG.run_evaluator(ev, os.path.join(d, "s.cap"), os.path.join(d, "s.net"), os.path.join(d, "out.route"))
        c2e = e.get("open_nets") == 0 and not e["evaluator_assert"] and e.get("eval_num_nets") == len(nets)
        print(f"  official ISPD'24 evaluator on the rerouted toy: 0 open nets: {c2e} {e}")
        ok &= c2e

    # 3. exact pass: predicted gains add up to the exact score change; never worse; random multi-pin nets
    X, Y = 22, 19
    nets = []
    for i in range(70):
        k = int(rng.choice([2, 2, 3, 4, 6]))
        cells = set()
        while len(cells) < k:
            cells.add((int(rng.randint(X)), int(rng.randint(Y))))
        nets.append((i, f"r{i}", k, [(x, y, int(rng.choice([0, 0, 0, 1])), 2) for x, y in cells]))
    M = _synthetic_model(X, Y, lambda z, r: np.round(r.uniform(0, 2.5, (X, Y)), 1), nets, seed=3)
    c3 = True
    for rule in ("asrouted", "cugr2"):
        R = Router(M, [(nm, _EMPTY) for _, nm, _, _ in nets], rule)
        R.hist[1:] = rng.uniform(0, 30, R.hist[1:].shape)          # a deliberately bad starting point
        for i in range(len(nets)):
            R.rip(i)
            s, _ = R.route_net(i, int(rng.randint(0, 6)))
            R.commit(i, s)
        R.hist[:] = 0
        m0 = R.metrics()
        st = R.polish(range(len(nets)), 60, margin=5)
        m1 = R.metrics()
        gain = m0["score_exact"] - m1["score_exact"]
        c3 &= abs(gain - st["predicted_gain"]) < 1e-3 and m1["score_dgr"] <= m0["score_dgr"] and st["accepted"] > 0
        c3 &= len(R.opens()) == 0
        if rule == "cugr2":       # a route made under CUGR2's pin rule already has every pin stack
            c3 &= sum(len(pin_stack_extension(s, [tuple(int(v) for v in q) for q in M["nets"][i][3]]))
                      for i, s in enumerate(R.segs)) == 0
        print(f"  exact pass ({rule}): accepted {st['accepted']}/{st['tried']}, predicted gain "
              f"{st['predicted_gain']:.3f} == exact score drop {gain:.3f}, score {m0['score_dgr']:,.1f} -> "
              f"{m1['score_dgr']:,.1f}, all connected: {c3}")
    ok &= c3

    # 4. CUGR2 pin rule on ispd1819_to_igr's CUGR2-style toy guide (stacks already there) and on stripped routes
    d2 = tempfile.mkdtemp(prefix="rrr_ig_")
    gx, gy, cap, trees = IG._toy_dump(d2)
    IG.convert(d2, os.path.join(d2, "t.def"), os.path.join(d2, "t.lef"), os.path.join(d2, "model"), "toy")
    Mt = IG.load_model(os.path.join(d2, "model"))
    IG._toy_guide(d2, gx, gy, trees, Mt["names"], Mt["dirs"], 7, 6)
    IG.guide_to_route(Mt, os.path.join(d2, "t.guide"), os.path.join(d2, "t.route"))
    rt = read_route(os.path.join(d2, "t.route"))
    _, add0 = restore_pin_stacks(Mt, rt)
    # n0 (pins (1,1) and (4,4), lo 0, hi 2) stripped to a via 0-1 at (1,1) and a Metal2 wire up to (1,4):
    # (1,1) needs 1-2 (+1), the untouched pin cell (4,4) needs the whole stack 0-2 (+2)
    strip = [(nm, np.array([(1, 1, 0, 1, 1, 1), (1, 1, 1, 1, 4, 1)], dtype=np.int32)) if nm == "n0" else (nm, s)
             for nm, s in rt]
    _, add1 = restore_pin_stacks(Mt, strip)
    c4 = add0 == 0 and add1 == 3
    print(f"  CUGR2 pin rule: CUGR2-style route unchanged (+{add0} vias); stripped n0 gets its stacks back (+{add1}): {c4}")
    ok &= c4
    # 5. DR-aware mode (CUGR2 via demand + via-demand overflow + spare-capacity hinge)
    dr = dict(m=0.2, wm=100.0, w1=500.0, b_blk=1.0, b_pin=1.0, p0=2.0)
    X, Y = 15, 12
    nets5 = []
    for i in range(40):
        k = int(rng.choice([2, 2, 3, 4]))
        cells = set()
        while len(cells) < k:
            cells.add((int(rng.randint(X)), int(rng.randint(Y))))
        nets5.append((i, f"d{i}", k, [(x, y, int(rng.choice([0, 0, 1])), 2) for x, y in cells]))
    M5 = _synthetic_model(X, Y, lambda z, r: np.round(r.uniform(0, 3, (X, Y)), 1), nets5, seed=5)
    c5, worst = True, 0.0
    R = Router(M5, [(nm, _EMPTY) for _, nm, _, _ in nets5], "cugr2", dr)
    R.use[1:] = rng.randint(0, 3, R.use[1:].shape).astype(np.int32)
    R.vd[1:] = rng.uniform(0, 1.5, R.vd[1:].shape)
    R.hist[1:] = rng.uniform(0, 5, R.hist[1:].shape)
    for i in range(len(nets5)):
        if len(R.pins[i]) != 2:
            continue
        pa, pb = R.pins[i]
        sg, c = R.route_net(i, 100)
        ref = _ref_dijkstra(R, pa, pb)
        stack = 0.0
        for q in (pa, pb):
            for z in range(q[2], q[3]):
                stack += R.lib.rrr_cost(np.array([[q[0], q[1], z, q[0], q[1], z + 1]], dtype=np.int32).ctypes.data, 1)
        worst = max(worst, abs(c - (ref + stack)))
    c5 &= worst < 1e-6
    print(f"  DR mode: A* = Python Dijkstra with via-demand / margin costs on 2-pin nets: {worst < 1e-6} "
          f"(max err {worst:.2e})")
    R = Router(M5, [(nm, _EMPTY) for _, nm, _, _ in nets5], "cugr2", dr)
    R.hist[1:] = rng.uniform(0, 30, R.hist[1:].shape)
    for i in range(len(nets5)):
        R.rip(i)
        sg, _ = R.route_net(i, int(rng.randint(0, 5)))
        R.commit(i, sg)
    R.hist[:] = 0
    d5 = tempfile.mkdtemp(prefix="rrr_dr_")
    write_route(R.names, R.segs, os.path.join(d5, "a.route"))
    dem = IG.cugr2_demand(M5, os.path.join(d5, "a.route"))
    vd_ok = np.allclose(dem[1:] - R.use[1:], R.vd[1:], atol=1e-9)
    m0 = R.metrics()
    st = R.polish(range(len(nets5)), 60, margin=4)
    m1 = R.metrics()
    gain = m0["score_proxy_exact"] - m1["score_proxy_exact"]
    R2 = Router(M5, [(n, sg) for n, sg in zip(R.names, R.segs)], "cugr2", dr)      # fresh via demand from the routes
    m2 = R2.metrics()
    fresh_ok = abs(m2["score_proxy_exact"] - m1["score_proxy_exact"]) < 1e-6
    ok5 = vd_ok and abs(gain - st["predicted_gain"]) < 1e-3 and st["accepted"] > 0 and fresh_ok and \
        m1["score_proxy"] <= m0["score_proxy"] and len(R.opens()) == 0
    print(f"  DR mode: via demand == ispd1819_to_igr.cugr2_demand (GridGraph::commitVia): {vd_ok}; exact pass "
          f"{st['accepted']}/{st['tried']} nets, predicted {st['predicted_gain']:.3f} == proxy drop {gain:.3f}, "
          f"fresh rebuild reproduces the proxy: {fresh_ok}; all connected: {ok5}")
    c5 &= ok5
    ok &= c5
    # 6. per-edge margin map (ispd1819_rrr_adm.py): router == Python Dijkstra with the map; a constant map == the scalar margin
    rng6 = np.random.RandomState(11)
    marg = rng6.uniform(0.0, 0.6, (M5["L"], M5["X"], M5["Y"]))
    dr6 = dict(dr, adm_map=marg)
    R6 = Router(M5, [(nm, _EMPTY) for _, nm, _, _ in nets5], "cugr2", dr6)
    R6.use[1:] = rng6.randint(0, 3, R6.use[1:].shape).astype(np.int32)
    R6.vd[1:] = rng6.uniform(0, 1.5, R6.vd[1:].shape)
    worst6 = 0.0
    for i in range(len(nets5)):
        if len(R6.pins[i]) != 2:
            continue
        pa, pb = R6.pins[i]
        sg, c = R6.route_net(i, 100)
        ref = _ref_dijkstra_map(R6, pa, pb)
        stack = 0.0
        for q in (pa, pb):
            for z in range(q[2], q[3]):
                stack += R6.lib.rrr_cost(np.array([[q[0], q[1], z, q[0], q[1], z + 1]], dtype=np.int32).ctypes.data, 1)
        worst6 = max(worst6, abs(c - (ref + stack)))
    c6a = worst6 < 1e-6
    routes6 = [(nm, R.segs[i]) for i, nm in enumerate(R.names)]
    Ra = Router(M5, routes6, "cugr2", dict(dr, m=0.2))          # the C core is global: price Ra before Rb exists
    ma, ca = Ra.metrics(), [Ra.cost(sg) for sg in Ra.segs]
    Rb = Router(M5, routes6, "cugr2", dict(dr, m=0.35, adm_map=np.full((M5["L"], M5["X"], M5["Y"]), 0.2)))
    mb, cb = Rb.metrics(), [Rb.cost(sg) for sg in Rb.segs]
    c6b = abs(ma["score_proxy_exact"] - mb["score_proxy_exact"]) < 1e-6 and max(abs(x - y) for x, y in zip(ca, cb)) < 1e-9
    print(f"  margin map: A* == Python Dijkstra with per-edge margins: {c6a} (max err {worst6:.2e}); constant map 0.2 == "
          f"scalar margin 0.2 (proxy {ma['score_proxy_exact']:.3f} vs {mb['score_proxy_exact']:.3f}): {c6b}")
    ok &= c6a and c6b
    import shutil
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(d2, ignore_errors=True)
    shutil.rmtree(d5, ignore_errors=True)
    print(f"SELF-TEST {'PASS' if ok else 'FAIL'} ({time.time() - t0:.1f}s)")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=["rrr", "pinrule", "pick", "drscore", "admmap"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--model")
    ap.add_argument("--route")
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--pin_rule", choices=["asrouted", "cugr2"], default="asrouted")
    ap.add_argument("--budget", type=float, default=3600.0, help="negotiation time budget (s)")
    ap.add_argument("--max_iters", type=int, default=100)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--margin", type=int, default=10)
    ap.add_argument("--margin_factor", type=float, default=4.0)
    ap.add_argument("--margin_max", type=int, default=0, help="0 = whole chip")
    ap.add_argument("--hist", type=float, default=1.0)
    ap.add_argument("--ripup", choices=["one", "all"], default="one")
    ap.add_argument("--polish", choices=["all", "changed", "none"], default="all")
    ap.add_argument("--polish_budget", type=float, default=1800.0)
    ap.add_argument("--polish_margin", type=int, default=3)
    ap.add_argument("--polish_passes", type=int, default=2)
    ap.add_argument("--dr", action="store_true", help="DR-aware cost (CUGR2 via demand + spare-capacity hinge); off = DGR")
    ap.add_argument("--dr_margin", type=float, default=0.1, help="hinge above (1 - m) * capacity")
    ap.add_argument("--dr_wm", type=float, default=100.0, help="weight per unit of demand above the margin")
    ap.add_argument("--dr_w1", type=float, default=500.0, help="weight per unit of overflow caused by via demand")
    ap.add_argument("--dr_blk", type=float, default=1.0, help="extra hinge weight next to blocked edges")
    ap.add_argument("--dr_pin", type=float, default=1.0, help="extra hinge weight at pin-dense G-cells (Metal2/3)")
    ap.add_argument("--dr_p0", type=float, default=4.0, help="pin count that gives the full pin weight")
    ap.add_argument("--evaluator")
    ap.add_argument("--adm_map", help="per-edge margin map (npz 'marg' [L, X, Y]) for the DR hinge; overrides --dr_margin")
    ap.add_argument("--adm_rule", choices=["util", "pin", "max", "and", "cap", "capup"], default="util")
    ap.add_argument("--adm_lo", type=float, default=0.2, help="margin where s_e = 0")
    ap.add_argument("--adm_hi", type=float, default=0.4, help="margin where s_e = 1")
    ap.add_argument("--adm_u_lo", type=float, default=0.7, help="regional utilisation where the margin starts to rise")
    ap.add_argument("--adm_u_hi", type=float, default=0.9, help="regional utilisation of full margin")
    ap.add_argument("--adm_p_lo", type=float, default=1.0, help="regional pin density where the margin starts to rise")
    ap.add_argument("--adm_p_hi", type=float, default=4.0, help="regional pin density of full margin")
    ap.add_argument("--adm_win", type=int, default=5, help="window (G-cells) of the regional means")
    ap.add_argument("--adm_layers", default="1,2", help="layers (0 = Metal1) where the margin adapts; elsewhere --adm_lo")
    ap.add_argument("--adm_uwin", type=int, default=0, help="window of the regional utilisation for rule capup (0 = --adm_win)")
    ap.add_argument("--adm_from_pred", help="npz with a predicted utilisation map 'util' [L, X, Y] (Arm C)")
    ap.add_argument("--self_test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.cmd == "rrr":
        return cmd_rrr(a)
    if a.cmd == "pinrule":
        return cmd_pinrule(a)
    if a.cmd == "pick":
        return cmd_pick(a.files)
    if a.cmd == "drscore":
        return cmd_drscore(a)
    if a.cmd == "admmap":
        return cmd_admmap(a)
    ap.error("need a command or --self_test")


if __name__ == "__main__":
    sys.exit(main())
