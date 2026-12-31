#!/usr/bin/env python3
"""ispd1819_to_igr.py — CUGR2's G-cell model of an ISPD'18/19 chip as ISPD'24 .cap/.net, CUGR2-exact GR
metrics, and the guide <-> route bridges of the ISPD'18/19 new-flow comparison (RESULTS/ISPD1819_NEWFLOW.md).

Model = exactly what cu-gr-2 (this repo's fork, cu-gr-2/src) routes on, read from the files it dumps in
its working directory (GridGraph.cpp / GlobalRouter.cpp / PatternRoute.cpp):
  layout.txt      X Y m2_pitch, then per layer: index pitch unit_length_short_cost layerMinLength
  edge_length.txt distances between G-cell centres along x (X-1 ints), then along y (Y-1 ints)
  capacity3D.txt  layers 1..L-1: direction (0 = H, 1 = V), then the static edge capacities
                  (H: X-1 rows of Y values, edge (x,y)-(x+1,y); V: X rows of Y-1 values, edge (x,y)-(x,y+1))
  tree.txt        stage-1 Steiner tree of every net: "tree name numPins index", then "x y lo hi node parent";
                  a node with lo <= hi is a pin G-cell, [lo, hi] = CUGR2's fixed layers (pin layers + 2)
  DEF GCELLGRID / DIEAREA -> the G-cell gridlines exactly as Design::read builds them (guide coordinates)
  LEF               -> routing-layer names (Metal1..Metal5)
ISPD'24 mapping: per-cell capacity cap[z][x][y] = capacity of the edge from (x,y) to the next cell in the
layer's direction, which is how the ISPD'24 evaluator and InstantGR read it (the trailing row/column is 0
and never used); layer 0 (Metal1) is not routable in either; pins = CUGR2's selected access point of every
pin G-cell, layer = lowest pin layer there. Header weights: 0.5 per M2 pitch of wire, 4 per via (CUGR2's
and ISPD'24's defaults), overflow weight W per layer (W = 5: ISPD'24 default; W = 500: ICCAD'19 weight).
InstantGR's reader asserts exactly 10 layers named metal1..metal10 with alternating directions and parses
plain decimals only, so its copy is padded with zero-capacity layers metal6..10 (a route that uses them is
rejected by `igr2route`).

GR metrics (`score`), computed as GlobalRouter::printStatistics does:
  wirelength = sum over wire edges of the centre distance (DBU) // m2_pitch     ("wire length (metric)")
  vias       = sum over via segments of |dz|                                    ("total via count")
  overflow   = int(sum over edges of max(0, #wires - capacity)), wires only     ("total wire overflow")
  + #overflowed edges, and the DGR / ICCAD'19 score 500*overflow + 4*vias + 0.5*wirelength.

  python ispd1819_to_igr.py prep  --chip C --bench_dir B --route_bin R --out D   # native CUGR2 dump + convert
  python ispd1819_to_igr.py score --model D --route X.route [--json J]
  python ispd1819_to_igr.py guide2route --model D --guide G --out X.route [--json J]
  python ispd1819_to_igr.py route2guide --model D --route X.route --out G [--pin_patches_from native.guide]
  python ispd1819_to_igr.py igr2route --model D --in X.PR_output --out X.route
  python ispd1819_to_igr.py --self_test
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

W_OF, W_VIA, W_WL = 500.0, 4.0, 0.5          # DGR (DAC'24) / ICCAD'19 weights
MIN_ROUTING_LAYER = 1                        # cu-gr-2 Parameters::min_routing_layer
PIN_PATCH_THRESHOLD, PIN_PATCH_PADDING = 20.0, 1
WIRE_PATCH_THRESHOLD, WIRE_PATCH_INFLATION = 2.0, 1.2
VIA_MULTIPLIER = 2.0                         # cu-gr-2 default (-vm), used by the base point


def log(m):
    print(f"[ispd1819 {time.strftime('%H:%M:%S')}] {m}", flush=True)


# ───────────────────────────────────────── model I/O ─────────────────────────────────────────

def read_gridlines(def_path):
    """Design::read step 5: for every GCELLGRID, gridlines[dim] += start + step*i (i = 1..num-1);
    add the die low end, sort, add the die high end if missing. X -> dim 0, Y -> dim 1."""
    die, g, seen = None, {0: [], 1: []}, False
    with open(def_path, errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("DIEAREA"):
                v = [int(t) for t in re.findall(r"-?\d+", s)]
                xs, ys = v[0::2], v[1::2]
                die = (min(xs), min(ys), max(xs), max(ys))
            elif s.startswith("GCELLGRID"):
                t = s.replace(";", " ").split()
                dim = 0 if t[1] == "X" else 1
                start, num, step = int(t[2]), int(t[4]), int(t[6])
                g[dim] += [start + step * i for i in range(1, num)]
                seen = True
            elif seen and s.startswith(("COMPONENTS", "NETS", "PINS", "VIAS")):
                break
    if die is None or not seen:
        raise ValueError(f"{def_path}: DIEAREA or GCELLGRID missing")
    out = []
    for dim in (0, 1):
        gl = sorted(g[dim] + [die[dim]])
        if gl[-1] != die[dim + 2]:
            gl.append(die[dim + 2])
        if any(b <= a for a, b in zip(gl, gl[1:])):
            raise ValueError(f"{def_path}: gridlines along dim {dim} are not strictly increasing")
        out.append(gl)
    return out


def read_lef_layers(lef_path):
    """Routing layers in LEF order -> [(name, dir)], dir 0 = HORIZONTAL, 1 = VERTICAL."""
    layers, cur = [], None
    with open(lef_path, errors="replace") as fh:
        for line in fh:
            t = line.split()
            if not t:
                continue
            if t[0] == "MACRO":
                break
            if cur is None:
                if t[0] == "LAYER" and len(t) == 2:          # definition line (no ';')
                    cur = {"name": t[1]}
                continue
            if t[0] == "TYPE":
                cur["type"] = t[1].rstrip(";")
            elif t[0] == "DIRECTION":
                cur["dir"] = 0 if t[1].upper().startswith("HORIZONTAL") else 1
            elif t[0] == "END" and len(t) >= 2 and t[1] == cur["name"]:
                if cur.get("type") == "ROUTING":
                    layers.append((cur["name"], cur.get("dir", -1)))
                cur = None
    return layers


def read_dump(dump_dir):
    """cu-gr-2 dump files -> dict (see module doc)."""
    with open(os.path.join(dump_dir, "layout.txt")) as fh:
        X, Y, m2 = fh.readline().split()
        X, Y, m2 = int(X), int(Y), int(float(m2))
        lay = [l.split() for l in fh if l.strip()]
    L = len(lay)
    pitch = [int(float(l[1])) for l in lay]
    short = [float(l[2]) for l in lay]
    minlen = [float(l[3]) for l in lay]
    with open(os.path.join(dump_dir, "edge_length.txt")) as fh:
        ex = np.array(fh.readline().split(), dtype=np.int64)
        ey = np.array(fh.readline().split(), dtype=np.int64)
    if len(ex) != X - 1 or len(ey) != Y - 1:
        raise ValueError(f"edge_length.txt sizes {len(ex)},{len(ey)} != {X - 1},{Y - 1}")
    cap = np.zeros((L, X, Y), dtype=np.float64)
    dirs = [-1] * L
    with open(os.path.join(dump_dir, "capacity3D.txt")) as fh:
        for z in range(MIN_ROUTING_LAYER, L):
            d = int(fh.readline())
            dirs[z] = d
            nx, ny = (X - 1, Y) if d == 0 else (X, Y - 1)
            for x in range(nx):
                row = np.array(fh.readline().split(), dtype=np.float64)
                if len(row) != ny:
                    raise ValueError(f"capacity3D layer {z} row {x}: {len(row)} values, expected {ny}")
                cap[z, x, :ny] = row
        if fh.read().strip():
            raise ValueError("capacity3D.txt has trailing data")
    nets = read_tree(os.path.join(dump_dir, "tree.txt"))
    return dict(X=X, Y=Y, L=L, m2=m2, pitch=pitch, short=short, minlen=minlen, ex=ex, ey=ey,
                cap=cap, dirs=dirs, nets=nets)


def read_tree(path):
    """tree.txt -> list of (index, name, numPins, [(x, y, lo, hi), ...] pin G-cells, deduplicated),
    sorted by CUGR2 net index (= the order of its guide file)."""
    nets, cur = [], None
    with open(path) as fh:
        for line in fh:
            t = line.split()
            if not t:
                continue
            if t[0] == "tree":
                cur = (int(t[3]), t[1], int(t[2]), {})
                nets.append(cur)
                continue
            x, y, lo, hi = int(t[0]), int(t[1]), int(t[2]), int(t[3])
            if lo <= hi:
                p = cur[3].get((x, y))
                cur[3][(x, y)] = (lo, hi) if p is None else (min(p[0], lo), max(p[1], hi))
    nets.sort(key=lambda n: n[0])
    return [(i, nm, k, [(x, y, lo, hi) for (x, y), (lo, hi) in pins.items()]) for i, nm, k, pins in nets]


def save_model(M, out_dir, gx, gy, names):
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "model.npz"), cap=M["cap"], ex=M["ex"], ey=M["ey"],
                        gx=np.array(gx, dtype=np.int64), gy=np.array(gy, dtype=np.int64))
    meta = {k: M[k] for k in ("X", "Y", "L", "m2", "pitch", "short", "minlen", "dirs")}
    meta["names"] = names
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    with open(os.path.join(out_dir, "pins.txt"), "w") as fh:
        for i, nm, k, pins in M["nets"]:
            fh.write(f"{i} {nm} {k} " + " ".join(f"{x} {y} {lo} {hi}" for x, y, lo, hi in pins) + "\n")


def load_model(out_dir, with_pins=True):
    with open(os.path.join(out_dir, "meta.json")) as fh:
        M = json.load(fh)
    z = np.load(os.path.join(out_dir, "model.npz"))
    M.update(cap=z["cap"], ex=z["ex"], ey=z["ey"], gx=z["gx"].tolist(), gy=z["gy"].tolist())
    M["px"] = np.concatenate([[0], np.cumsum(M["ex"])]).astype(np.int64)    # centre offsets
    M["py"] = np.concatenate([[0], np.cumsum(M["ey"])]).astype(np.int64)
    M["dir"] = dir_dict = {}
    for z_, d in enumerate(M["dirs"]):
        dir_dict[z_] = d
    if with_pins:
        nets = []
        with open(os.path.join(out_dir, "pins.txt")) as fh:
            for line in fh:
                t = line.split()
                v = list(map(int, t[3:]))
                nets.append((int(t[0]), t[1], int(t[2]),
                             [tuple(v[j:j + 4]) for j in range(0, len(v), 4)]))
        M["nets"] = nets
    return M


def fmt_num(v):
    """Plain decimal (InstantGR's reader has no exponent and no sign)."""
    if v < 0:
        raise ValueError(f"negative number {v}")
    if float(v).is_integer():
        return str(int(v))
    s = f"{v:.10f}".rstrip("0").rstrip(".")
    return s if s else "0"


def write_cap(M, path, w_of, pad_to=None):
    """ISPD'24 .cap. pad_to=10 appends zero-capacity layers (InstantGR needs L == 10)."""
    L, X, Y = M["L"], M["X"], M["Y"]
    LL = pad_to or L
    dirs = list(M["dirs"])
    dirs[0] = 1 - dirs[1]                               # Metal1 (never routed): alternate
    while len(dirs) < LL:
        dirs.append(1 - dirs[-1])
    minlen = list(M["minlen"]) + [M["minlen"][-1]] * (LL - L)
    with open(path + ".part", "w") as fh:
        fh.write(f"{LL} {X} {Y}\n")
        fh.write(" ".join([fmt_num(W_WL / M["m2"]), fmt_num(W_VIA)] + [fmt_num(w_of)] * LL) + "\n")
        fh.write(" ".join(str(int(v)) for v in M["ex"]) + "\n")
        fh.write(" ".join(str(int(v)) for v in M["ey"]) + "\n")
        zero_row = " ".join(["0"] * X) + "\n"
        cache = M.setdefault("_captext", {})
        for z in range(LL):
            fh.write(f"metal{z + 1} {dirs[z]} {fmt_num(minlen[z])}\n")
            if z == 0 or z >= L:
                fh.write(zero_row * Y)
                continue
            if z not in cache:
                c = M["cap"][z]
                cache[z] = "".join(" ".join(fmt_num(round(float(v), 6)) for v in c[:, y]) + "\n" for y in range(Y))
            fh.write(cache[z])
    os.replace(path + ".part", path)


def write_net(M, path):
    with open(path + ".part", "w") as fh:
        for i, nm, k, pins in M["nets"]:
            fh.write(nm + "\n(\n")
            for x, y, lo, hi in pins:
                fh.write(f"[({lo}, {x}, {y})]\n")
            fh.write(")\n")
    os.replace(path + ".part", path)


def check_instantgr_inputs(cap_path, net_path):
    """Re-implements the asserts of InstantGR's reader (src/database.hpp)."""
    problems = []
    with open(cap_path) as fh:
        L, X, Y = map(int, fh.readline().split())
        if L != 10:
            problems.append(f"L = {L} (InstantGR asserts 10)")
        hdr = fh.readline()
        if re.search(r"[eE\-]", hdr):
            problems.append("header has exponent or sign")
        fh.readline(); fh.readline()
        prev = None
        for z in range(L):
            t = fh.readline().split()
            if t[0] != f"metal{z + 1}":
                problems.append(f"layer {z} named {t[0]}")
            d = int(t[1])
            if prev is not None and d == prev:
                problems.append(f"layer {z} direction repeats")
            prev = d
            for _ in range(Y):
                row = fh.readline()
                if re.search(r"[eE\-]", row):
                    problems.append(f"layer {z}: exponent/sign in capacity")
                    break
    worst = 0
    with open(net_path) as fh:
        for line in fh:
            if line.startswith("["):
                worst = max(worst, line.count("("))
    if worst >= 20:
        problems.append(f"a pin has {worst} access points (InstantGR asserts < 20)")
    return problems


# ───────────────────────────────────────── routes ─────────────────────────────────────────

def iter_route(path):
    """ISPD'24 G-cell route -> (name, [(xl, yl, zl, xh, yh, zh), ...])."""
    name, segs = None, []
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if name is None:
                name, segs = s, []
            elif s == "(":
                continue
            elif s == ")":
                yield name, segs
                name = None
            else:
                v = s.split()
                segs.append(tuple(int(a) for a in v[:6]))


def norm_seg(s):
    xl, yl, zl, xh, yh, zh = s
    if zl != zh:
        return (xl, yl, min(zl, zh), xh, yh, max(zl, zh))
    return (min(xl, xh), min(yl, yh), zl, max(xl, xh), max(yl, yh), zh)


class Usage:
    """Wire usage per (layer, edge) with difference arrays, plus WL / via counters."""

    def __init__(self, M):
        self.M = M
        L, X, Y = M["L"], M["X"], M["Y"]
        self.diff = np.zeros((L, X + 1, Y + 1), dtype=np.int64)
        self.wl_dbu = 0
        self.vias = 0
        self.bad = 0
        self.buf = []

    def add(self, s, sign=1):
        xl, yl, zl, xh, yh, zh = s
        if zl != zh:
            if xl != xh or yl != yh:
                self.bad += 1
            else:
                self.vias += sign * abs(zh - zl)
            return
        self.buf.append((zl, xl, yl, xh, yh, sign))
        if len(self.buf) >= 1_000_000:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        a = np.array(self.buf, dtype=np.int64)
        self.buf = []
        z, xl, yl, xh, yh, sg = a.T
        d = np.array([self.M["dirs"][k] if k < len(self.M["dirs"]) else -1 for k in range(64)])[z]
        h = (d == 0) & (yl == yh) & (xh > xl) & (z >= MIN_ROUTING_LAYER)
        v = (d == 1) & (xl == xh) & (yh > yl) & (z >= MIN_ROUTING_LAYER)
        zero = (xl == xh) & (yl == yh)
        self.bad += int((~(h | v | zero)).sum())
        np.add.at(self.diff, (z[h], xl[h], yl[h]), sg[h])
        np.add.at(self.diff, (z[h], xh[h], yl[h]), -sg[h])
        np.add.at(self.diff, (z[v], xl[v], yl[v]), sg[v])
        np.add.at(self.diff, (z[v], xl[v], yh[v]), -sg[v])
        px, py = self.M["px"], self.M["py"]
        self.wl_dbu += int((sg[h] * (px[xh[h]] - px[xl[h]])).sum() + (sg[v] * (py[yh[v]] - py[yl[v]])).sum())

    def usage(self):
        self.flush()
        L, X, Y = self.M["L"], self.M["X"], self.M["Y"]
        u = np.zeros((L, X, Y), dtype=np.int64)
        for z in range(MIN_ROUTING_LAYER, L):
            c = np.cumsum(self.diff[z], axis=0 if self.M["dirs"][z] == 0 else 1)
            u[z] = c[:X, :Y]
        return u


def metrics(M, U):
    u = U.usage()
    cap = np.maximum(M["cap"], 0.0)
    of = np.where((u > 0) & (u > cap), u - cap, 0.0)
    of[:MIN_ROUTING_LAYER] = 0.0
    total_of = float(of.sum())
    wl = U.wl_dbu // M["m2"]
    res = dict(wirelength=int(wl), vias=int(U.vias), overflow=int(total_of), overflow_exact=round(total_of, 4),
               overflow_edges=int((of > 0).sum()), max_edge_overflow=round(float(of.max()), 4),
               wl_dbu=int(U.wl_dbu), bad_segments=int(U.bad))
    res["score_dgr"] = W_OF * res["overflow"] + W_VIA * res["vias"] + W_WL * res["wirelength"]
    res["score_dgr_parts"] = dict(overflow=W_OF * res["overflow"], vias=W_VIA * res["vias"],
                                  wirelength=W_WL * res["wirelength"])
    return res


def score_route(M, route_path):
    U = Usage(M)
    nets = 0
    names = set()
    for name, segs in iter_route(route_path):
        nets += 1
        names.add(name)
        for s in segs:
            U.add(norm_seg(s))
    r = metrics(M, U)
    r["nets_in_route"] = nets
    if "nets" in M:          # multi-pin nets absent from the route: the evaluator only counts them as "incompleted"
        r["missing_multipin_nets"] = sum(1 for _, nm, _, p in M["nets"] if len(p) > 1 and nm not in names)
    return r


def run_evaluator(evaluator, cap, net, route):
    """Official ISPD'24 evaluator -> dict (open nets, costs)."""
    p = subprocess.run([evaluator, cap, net, route], capture_output=True, text=True)
    out = p.stdout + p.stderr
    r = {"evaluator_rc": p.returncode}
    for key, pat in (("open_nets", r"Number of open nets\s*:\s*(\d+)"),
                     ("incomplete_nets", r"Number of incompleted nets\s*:\s*(\d+)"),
                     ("eval_wl_cost", r"wirelength cost\s+([\d.eE+-]+)"),
                     ("eval_via_cost", r"via cost\s+([\d.eE+-]+)"),
                     ("eval_overflow_cost", r"overflow cost\s+([\d.eE+-]+)"),
                     ("eval_total_cost", r"total cost\s+([\d.eE+-]+)"),
                     ("eval_num_nets", r"Num nets = (\d+)")):
        m = re.findall(pat, out)
        if m:
            r[key] = float(m[-1]) if "." in m[-1] or "e" in m[-1].lower() else int(m[-1])
    r["evaluator_assert"] = "Assertion" in out
    return r


# ─────────────────────────────────── guide -> route (old arms) ───────────────────────────────────

def guide_to_route(M, guide_path, out_path):
    """CUGR2 guide (getGuides: tree-edge boxes + pin-access and wire patches) -> G-cell route.
    Wires: boxes one G-cell wide across the layer's direction and >= 2 long along it (only tree edges
    look like that). Vias: at every G-cell the stack spans [min, max] of the layers of the wire ends
    there plus, at a model pin G-cell the route visits, CUGR2's fixed layers [lo, hi] - exactly how
    PatternRoute::getRoutingTree builds a node. 1-cell and 2-D boxes are otherwise patches."""
    lname = {n: z for z, n in enumerate(M["names"])}
    ix = {v: i for i, v in enumerate(M["gx"])}
    iy = {v: i for i, v in enumerate(M["gy"])}
    pins = {nm: p for _, nm, _, p in M["nets"]}
    dirs = M["dirs"]
    st = dict(nets=0, wire_boxes=0, cell_boxes=0, area_boxes=0, odd_boxes=0, unknown_nets=0,
              pins_total=0, pins_unvisited=0, vias=0, nets_with_unvisited_pin=0)
    seen = set()
    out = open(out_path + ".part", "w")

    def flush(name, boxes):
        st["nets"] += 1
        seen.add(name)
        wires, ends, touched = [], {}, set()
        for xl, yl, xh, yh, z in boxes:
            d = dirs[z] if z >= MIN_ROUTING_LAYER else -1
            if d == 0 and yl == yh and xh > xl:
                wires.append((xl, yl, z, xh, yh, z)); ends.setdefault((xl, yl), set()).add(z)
                ends.setdefault((xh, yh), set()).add(z); st["wire_boxes"] += 1
            elif d == 1 and xl == xh and yh > yl:
                wires.append((xl, yl, z, xh, yh, z)); ends.setdefault((xl, yl), set()).add(z)
                ends.setdefault((xh, yh), set()).add(z); st["wire_boxes"] += 1
            elif xl == xh and yl == yh:
                touched.add((xl, yl)); st["cell_boxes"] += 1
            elif xl != xh and yl != yh:
                st["area_boxes"] += 1
            else:
                st["odd_boxes"] += 1
        anchors = {k: set(v) for k, v in ends.items()}
        pp = pins.get(name)
        if pp is None:
            st["unknown_nets"] += 1
            pp = []
        bad = 0
        for x, y, lo, hi in pp:
            st["pins_total"] += 1
            if (x, y) in anchors or (x, y) in touched or not wires:
                anchors.setdefault((x, y), set()).update((lo, hi))
            else:
                st["pins_unvisited"] += 1
                bad = 1
        st["nets_with_unvisited_pin"] += bad
        out.write(name + "\n(\n")
        for s in wires:
            out.write("%d %d %d %d %d %d\n" % s)
        for (x, y), zs in anchors.items():
            a, b = min(zs), max(zs)
            if b > a:
                out.write("%d %d %d %d %d %d\n" % (x, y, a, x, y, b))
                st["vias"] += b - a
        out.write(")\n")

    name, boxes = None, []
    with open(guide_path) as fh:
        for line in fh:
            t = line.split()
            if not t:
                continue
            if name is None:
                name, boxes = t[0], []
            elif t[0] == "(":
                continue
            elif t[0] == ")":
                flush(name, boxes)
                name = None
            else:
                boxes.append((ix[int(t[0])], iy[int(t[1])], ix[int(t[2])] - 1, iy[int(t[3])] - 1, lname[t[4]]))
    out.close()
    os.replace(out_path + ".part", out_path)
    st["model_nets_missing"] = sum(1 for _, nm, _, _ in M["nets"] if nm not in seen)
    return st


# ─────────────────────────────────── route -> guide (new arms) ───────────────────────────────────

def cugr2_demand(M, route_path):
    """GridGraph::commitTree demand of a whole route: 1 per wire edge, and per via (l, l+1) at (x, y)
    minLen / (lower + higher edge length) * via_multiplier on the edges next to (x, y) on both layers."""
    L, X, Y = M["L"], M["X"], M["Y"]
    U = Usage(M)
    via_pts = {z: [] for z in range(L - 1)}
    for _, segs in iter_route(route_path):
        for s in segs:
            s = norm_seg(s)
            U.add(s)
            if s[2] != s[5]:
                for z in range(s[2], s[5]):
                    via_pts[z].append((s[0], s[1]))
    dem = U.usage().astype(np.float64)
    for z, pts in via_pts.items():
        if not pts:
            continue
        a = np.array(pts, dtype=np.int64)
        x, y = a[:, 0], a[:, 1]
        for l in (z, z + 1):
            d = M["dirs"][l] if l >= MIN_ROUTING_LAYER else (1 - M["dirs"][1])
            e = M["ex"] if d == 0 else M["ey"]
            c = x if d == 0 else y
            n = X if d == 0 else Y
            low_len = np.where(c > 0, e[np.maximum(c - 1, 0)], 0)
            high_len = np.where(c < n - 1, e[np.minimum(c, n - 2)], 0)
            dm = M["minlen"][l] / np.maximum(low_len + high_len, 1) * VIA_MULTIPLIER
            m1 = low_len > 0
            if d == 0:
                np.add.at(dem[l], (x[m1] - 1, y[m1]), dm[m1])
            else:
                np.add.at(dem[l], (x[m1], y[m1] - 1), dm[m1])
            m2 = high_len > 0
            np.add.at(dem[l], (x[m2], y[m2]), dm[m2])
    return dem


def route_to_guide(M, route_path, out_path, pin_patches_from=None):
    """GlobalRouter::getGuides on a G-cell route: tree-edge boxes, pin-access patches (copied from a
    CUGR2 guide of the same chip when given: its Metal1 boxes are the patches of ALL pin access points,
    put on Metal1..Metal3 as CUGR2 does; else CUGR2's rule at the model's pin G-cells) and wire patches
    (CUGR2's rule with the route's own CUGR2 demand)."""
    gx, gy, names, dirs = M["gx"], M["gy"], M["names"], M["dirs"]
    X, Y, L = M["X"], M["Y"], M["L"]
    spare = M["cap"] - cugr2_demand(M, route_path)
    m1 = None
    if pin_patches_from:
        m1 = {}
        name = None
        with open(pin_patches_from) as fh:
            for line in fh:
                t = line.split()
                if not t:
                    continue
                if name is None:
                    name = t[0]
                elif t[0] == "(":
                    continue
                elif t[0] == ")":
                    name = None
                elif t[4] == names[0]:
                    m1.setdefault(name, set()).add(" ".join(t[:4]))
    pins = {nm: p for _, nm, _, p in M["nets"]}
    st = dict(nets=0, boxes=0, pin_patch=0, wire_patch=0)
    out = open(out_path + ".part", "w")
    for name, segs in iter_route(route_path):
        st["nets"] += 1
        boxes = set()
        for s in segs:
            xl, yl, zl, xh, yh, zh = norm_seg(s)
            if zl == zh:
                boxes.add((xl, yl, xh, yh, zl))
            else:
                for z in range(zl, zh + 1):
                    boxes.add((xl, yl, xl, yl, z))
        lines = set()
        if m1 is not None:
            for b in m1.get(name, ()):
                for z in range(0, MIN_ROUTING_LAYER + 2):
                    lines.add(f"{b} {names[z]}")
        else:
            for x, y, lo, hi in pins.get(name, ()):
                if lo < MIN_ROUTING_LAYER:
                    p = PIN_PATCH_PADDING if spare[MIN_ROUTING_LAYER, x, y] < PIN_PATCH_THRESHOLD else 0
                    for z in range(lo, MIN_ROUTING_LAYER + 2):
                        boxes.add((max(x - p, 0), max(y - p, 0), min(x + p, X - 1), min(y + p, Y - 1), z))
        st["pin_patch"] += len(lines)
        for s in segs:
            xl, yl, zl, xh, yh, zh = norm_seg(s)
            if zl != zh or zl < MIN_ROUTING_LAYER:
                continue
            d = dirs[zl]
            thr = WIRE_PATCH_THRESHOLD
            r = yl if d == 0 else xl
            lo, hi = (xl, xh) if d == 0 else (yl, yh)
            for c in range(lo, hi + 1):
                x, y = (c, r) if d == 0 else (r, c)
                patched = False
                if spare[zl, x, y] < thr:
                    for z in (zl - 1, zl + 1):
                        if z < MIN_ROUTING_LAYER or z >= L:
                            continue
                        if spare[z, x, y] >= 1.0:
                            boxes.add((x, y, x, y, z))
                            st["wire_patch"] += 1
                            patched = True
                thr = WIRE_PATCH_THRESHOLD if patched else thr * WIRE_PATCH_INFLATION
        out.write(name + "\n(\n")
        for xl, yl, xh, yh, z in boxes:
            out.write(f"{gx[xl]} {gy[yl]} {gx[xh + 1]} {gy[yh + 1]} {names[z]}\n")
        for l in lines:
            out.write(l + "\n")
        out.write(")\n")
        st["boxes"] += len(boxes) + len(lines)
    out.close()
    os.replace(out_path + ".part", out_path)
    return st


def fold_map(M, LL=10):
    """Layer map for folding the zero-capacity padding layers (>= L) onto the highest real layer (1..L-1) with the
    same preferred direction, using the direction list write_cap gives the padded copy."""
    L = M["L"]
    dirs = list(M["dirs"])
    dirs[0] = 1 - dirs[1]
    while len(dirs) < LL:
        dirs.append(1 - dirs[-1])
    return [z if z < L else max(k for k in range(1, L) if dirs[k] == dirs[z]) for z in range(LL)]


def igr_to_route(M, in_path, out_path, fold=False):
    """InstantGR PR_output on the padded 10-layer copy -> route on the 5-layer model (same G-cells).
    InstantGR occasionally puts a few segments on the zero-capacity padding layers (about 0.02% of segments).
    fold=False rejects such a route; fold=True moves each padding-layer wire to fold_map's real layer of the same
    direction and stretches each via over the folded layers of every layer it crossed, so connectivity is kept
    (the extra demand shows up as overflow on the top real layers)."""
    st = dict(nets=0, segs=0, above_top=0, folded=0, folded_dropped=0)
    fmap = fold_map(M) if fold else None
    with open(out_path + ".part", "w") as out:
        for name, segs in iter_route(in_path):
            st["nets"] += 1
            out.write(name + "\n(\n")
            for s in segs:
                s = norm_seg(s)
                if max(s[2], s[5]) >= M["L"]:
                    st["above_top"] += 1
                    if fold:
                        xl, yl, zl, xh, yh, zh = s
                        if zl == zh:
                            s = (xl, yl, fmap[zl], xh, yh, fmap[zh])
                        else:
                            zs = [fmap[z] for z in range(zl, zh + 1)]
                            if min(zs) == max(zs):
                                st["folded_dropped"] += 1
                                continue
                            s = (xl, yl, min(zs), xh, yh, max(zs))
                        st["folded"] += 1
                out.write("%d %d %d %d %d %d\n" % s)
                st["segs"] += 1
            out.write(")\n")
    if st["above_top"] and not fold:
        os.remove(out_path + ".part")
        raise SystemExit(f"{in_path}: {st['above_top']} segments on padding layers >= {M['L']}; route rejected")
    os.replace(out_path + ".part", out_path)
    return st


# ─────────────────────────────────────────── prep ───────────────────────────────────────────

def convert(dump_dir, def_path, lef_path, out_dir, chip):
    M = read_dump(dump_dir)
    gx, gy = read_gridlines(def_path)
    lef = read_lef_layers(lef_path)
    problems = []
    if len(gx) - 1 != M["X"] or len(gy) - 1 != M["Y"]:
        problems.append(f"DEF grid {len(gx) - 1}x{len(gy) - 1} != layout {M['X']}x{M['Y']}")
    cx = [(a + b) // 2 for a, b in zip(gx, gx[1:])]
    cy = [(a + b) // 2 for a, b in zip(gy, gy[1:])]
    if np.any(np.diff(cx) != M["ex"]) or np.any(np.diff(cy) != M["ey"]):
        problems.append("edge_length.txt != centre distances of the DEF gridlines")
    if len(lef) != M["L"]:
        problems.append(f"LEF has {len(lef)} routing layers, dump has {M['L']}")
    for z in range(MIN_ROUTING_LAYER, M["L"]):
        if lef[z][1] != M["dirs"][z]:
            problems.append(f"layer {z} direction LEF {lef[z][1]} != dump {M['dirs'][z]}")
    if problems:
        raise SystemExit("model check failed: " + "; ".join(problems))
    M["dirs"][0] = lef[0][1]
    names = [n for n, _ in lef]
    bad_names = [nm for _, nm, _, _ in M["nets"] if re.search(r"[()\s]", nm)]
    if bad_names:
        raise SystemExit(f"{len(bad_names)} net names contain '(' ')' or blanks, e.g. {bad_names[:3]}")
    save_model(M, out_dir, gx, gy, names)
    write_cap(M, os.path.join(out_dir, f"{chip}.cap"), w_of=W_OF)
    write_net(M, os.path.join(out_dir, f"{chip}.net"))
    igr = os.path.join(out_dir, "igr_in")
    os.makedirs(igr, exist_ok=True)
    for w in (5, 500):
        write_cap(M, os.path.join(igr, f"{chip}.w{w}.cap"), w_of=w, pad_to=10)
    shutil.copyfile(os.path.join(out_dir, f"{chip}.net"), os.path.join(igr, f"{chip}.net"))
    probs = []
    for w in (5, 500):
        probs += check_instantgr_inputs(os.path.join(igr, f"{chip}.w{w}.cap"), os.path.join(igr, f"{chip}.net"))
    npins = sum(len(p) for _, _, _, p in M["nets"])
    hi_pins = sum(1 for _, _, _, p in M["nets"] for q in p if q[2] >= MIN_ROUTING_LAYER)
    info = dict(chip=chip, X=M["X"], Y=M["Y"], L=M["L"], m2=M["m2"], nets=len(M["nets"]), pin_gcells=npins,
                pin_gcells_above_metal1=hi_pins, instantgr_input_problems=probs,
                cap_total_by_layer=[round(float(M["cap"][z].sum()), 1) for z in range(M["L"])])
    with open(os.path.join(out_dir, "convert.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    if probs:
        raise SystemExit("InstantGR input check failed: " + "; ".join(probs))
    return info


def prep(chip, bench_dir, route_bin, out_root, flags, wait_s=5400):
    """Native CUGR2 (only to dump its model) in an isolated temp dir, then convert. Claimed with an atomic
    mkdir so the CPU prep job and the GPU job never both do a chip; the loser waits for done.json."""
    cdir = os.path.join(out_root, chip)
    mdir = os.path.join(cdir, "model")
    done = os.path.join(mdir, "done.json")
    os.makedirs(cdir, exist_ok=True)
    claim = os.path.join(cdir, ".prep_claim")
    t0 = time.time()
    while True:
        if os.path.exists(done):
            log(f"{chip}: model already prepared")
            return json.load(open(done))
        try:
            os.mkdir(claim)
            break
        except FileExistsError:
            if os.path.exists(os.path.join(claim, "failed")):
                raise SystemExit(f"{chip}: an earlier prep failed ({claim}/failed); remove the claim to retry")
            if time.time() - t0 > wait_s:
                raise SystemExit(f"{chip}: waited {wait_s}s for another job's prep")
            time.sleep(20)
    tmp = None
    try:
        b = os.path.join(os.path.abspath(bench_dir), chip)          # CUGR2 runs in the temp dir
        lef, deff = os.path.join(b, f"{chip}.input.lef"), os.path.join(b, f"{chip}.input.def")
        tmp = tempfile.mkdtemp(prefix=f"cugr2_{chip}_", dir=os.environ.get("LOCAL") or os.environ.get("TMPDIR"))
        run_dir = os.path.dirname(route_bin)
        for f in ("POWV9.dat", "POST9.dat"):
            os.symlink(os.path.join(run_dir, f), os.path.join(tmp, f))
        guide = os.path.join(tmp, "native.guide")
        cmd = [route_bin, "-lef", lef, "-def", deff, "-output", guide] + flags.split()
        log(f"{chip}: native CUGR2 in {tmp}: {' '.join(cmd)}")
        t1 = time.time()
        with open(os.path.join(tmp, "route.log"), "w") as lf:
            rc = subprocess.call(cmd, cwd=tmp, stdout=lf, stderr=subprocess.STDOUT)
        rt = time.time() - t1
        if rc != 0:
            raise RuntimeError(f"CUGR2 exit {rc}")
        dump = os.path.join(cdir, "cugr2_dump")
        os.makedirs(dump, exist_ok=True)
        for f in ("layout.txt", "edge_length.txt", "capacity3D.txt", "tree.txt", "overflow_edges.txt",
                  "route.log", "heatmap.txt"):
            if os.path.exists(os.path.join(tmp, f)):
                shutil.copyfile(os.path.join(tmp, f), os.path.join(dump, f))
        info = convert(dump, deff, lef, mdir, chip)
        logt = open(os.path.join(tmp, "route.log"), errors="replace").read()
        for key, pat in (("wirelength", r"wire length \(metric\):\s+(\d+)"), ("vias", r"total via count:\s+(\d+)"),
                         ("overflow", r"total wire overflow:\s+(-?\d+)")):
            m = re.findall(pat, logt)
            info["fresh_native_" + key] = int(m[-1]) if m else None
        info["fresh_native_route_s"] = round(rt, 1)
        info["fresh_native_flags"] = flags
        stored = os.path.join(b, f"{chip}.cugr2_baseline.guide")
        info["fresh_native_guide_md5"] = md5(guide)
        info["stored_native_guide_md5"] = md5(stored) if os.path.exists(stored) else None
        if info["fresh_native_guide_md5"] != info["stored_native_guide_md5"]:
            shutil.move(guide, os.path.join(cdir, "native_fresh.guide"))
            info["fresh_native_guide_kept"] = os.path.join(cdir, "native_fresh.guide")
        shutil.rmtree(tmp, ignore_errors=True)
        with open(done + ".part", "w") as fh:
            json.dump(info, fh, indent=1)
        os.replace(done + ".part", done)
        log(f"{chip}: prepared {json.dumps(info)}")
        return info
    except BaseException as e:
        open(os.path.join(claim, "failed"), "w").write(repr(e))
        if tmp and os.path.exists(os.path.join(tmp, "route.log")):
            shutil.copyfile(os.path.join(tmp, "route.log"), os.path.join(cdir, "prep_failed_route.log"))
        raise


def md5(path):
    p = subprocess.run(["md5sum", path], capture_output=True, text=True)
    return p.stdout.split()[0] if p.returncode == 0 else None


# ───────────────────────────────────────── self test ─────────────────────────────────────────

def _toy_dump(d):
    """5-layer toy chip in cu-gr-2's dump format + DEF/LEF, and a CUGR2-like routing tree per net."""
    X, Y, L = 7, 6, 5
    os.makedirs(d, exist_ok=True)
    gx = [0, 3000, 6000, 9000, 12000, 15000, 18000, 20000]
    gy = [0, 3000, 6000, 9000, 12000, 15000, 17000]
    with open(os.path.join(d, "t.def"), "w") as fh:
        fh.write("UNITS DISTANCE MICRONS 2000 ;\nDIEAREA ( 0 0 ) ( 20000 17000 ) ;\n"
                 "GCELLGRID X 18000 DO 2 STEP 2000 ;\nGCELLGRID X 0 DO 7 STEP 3000 ;\n"
                 "GCELLGRID Y 15000 DO 2 STEP 2000 ;\nGCELLGRID Y 0 DO 6 STEP 3000 ;\nCOMPONENTS 0 ;\n")
    with open(os.path.join(d, "t.lef"), "w") as fh:
        for z in range(L):
            fh.write(f"LAYER Metal{z + 1}\n  TYPE ROUTING ;\n  DIRECTION {'HORIZONTAL' if z % 2 == 0 else 'VERTICAL'} ;\n"
                     f"END Metal{z + 1}\n")
            if z < L - 1:
                fh.write(f"LAYER Via{z + 1}\n  TYPE CUT ;\nEND Via{z + 1}\n")
        fh.write("VIA v12 DEFAULT\n  LAYER Metal1 ;\n  RECT -1 -1 1 1 ;\nEND v12\nMACRO X\nEND X\n")
    cx = [(a + b) // 2 for a, b in zip(gx, gx[1:])]
    cy = [(a + b) // 2 for a, b in zip(gy, gy[1:])]
    with open(os.path.join(d, "layout.txt"), "w") as fh:
        fh.write(f"{X} {Y} 200\n" + "".join(f"{z} 200 1.25 {360 + 100 * z}\n" for z in range(L)))
    with open(os.path.join(d, "edge_length.txt"), "w") as fh:
        fh.write(" ".join(str(b - a) for a, b in zip(cx, cx[1:])) + " \n")
        fh.write(" ".join(str(b - a) for a, b in zip(cy, cy[1:])) + " \n")
    rng = np.random.RandomState(3)
    cap = np.zeros((L, X, Y))
    with open(os.path.join(d, "capacity3D.txt"), "w") as fh:
        for z in range(1, L):
            dz = z % 2                       # Metal2 V, Metal3 H, ...
            fh.write(f"{dz}\n")
            nx, ny = (X - 1, Y) if dz == 0 else (X, Y - 1)
            for x in range(nx):
                row = np.round(rng.uniform(0.5, 3.0, ny), 4)
                row[rng.uniform(size=ny) < 0.15] = 0.0
                cap[z, x, :ny] = row
                fh.write(" ".join(str(v) for v in row) + "\n")
    # routing trees: (net, nodes[(x, y, layer)], edges[(a, b)]) — wires in preferred direction only
    # CUGR2-consistent: every pin node's via stack covers its fixed layers [lo, hi] (PatternRoute::getRoutingTree)
    trees = [
        ("n0", [(1, 1, 0), (1, 1, 2), (4, 1, 2), (4, 1, 1), (4, 4, 1), (4, 4, 0), (4, 4, 2)],
         [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6)], [(1, 1, 0, 2), (4, 4, 0, 2)]),
        ("n1", [(0, 0, 0), (0, 0, 3), (0, 3, 3), (0, 3, 4), (5, 3, 4), (5, 3, 0), (0, 3, 0)],
         [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (2, 6)], [(0, 0, 0, 2), (5, 3, 0, 2), (0, 3, 0, 2)]),
        ("n2", [(3, 2, 2), (3, 2, 4)], [(0, 1)], [(3, 2, 2, 4)]),             # single pin G-cell, pin on Metal3
        ("n3", [(2, 5, 0), (2, 5, 2), (6, 5, 2), (6, 5, 1), (6, 2, 1), (6, 2, 0), (2, 5, 4), (5, 5, 4), (5, 5, 3),
                (5, 0, 3), (5, 0, 0), (6, 2, 2)],
         [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (1, 6), (6, 7), (7, 8), (8, 9), (9, 10), (4, 11)],
         [(2, 5, 0, 2), (6, 2, 0, 2), (5, 0, 0, 2)]),
    ]
    with open(os.path.join(d, "tree.txt"), "w") as fh:
        for k, (nm, nodes, edges, pins) in enumerate(trees):
            fh.write(f"tree {nm} {len(pins)} {k}\n")
            for j, (x, y, lo, hi) in enumerate(pins):
                fh.write(f"{x} {y} {lo} {hi} {j} {j - 1}\n")
            fh.write("\n")
    return gx, gy, cap, trees


def _toy_guide(d, gx, gy, trees, names, dirs, X, Y, extra_patch=True):
    """CUGR2 getGuides on the toy trees (basic boxes + a padded pin patch + a 1-cell wire patch)."""
    with open(os.path.join(d, "t.guide"), "w") as fh:
        for nm, nodes, edges, pins in trees:
            fh.write(nm + "\n(\n")
            for a, b in edges:
                (x0, y0, z0), (x1, y1, z1) = nodes[a], nodes[b]
                if z0 == z1:
                    bx = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), z0)
                    fh.write(f"{gx[bx[0]]} {gy[bx[1]]} {gx[bx[2] + 1]} {gy[bx[3] + 1]} {names[z0]}\n")
                else:
                    for z in range(min(z0, z1), max(z0, z1) + 1):
                        fh.write(f"{gx[x0]} {gy[y0]} {gx[x0 + 1]} {gy[y0 + 1]} {names[z]}\n")
            if extra_patch:
                for x, y, lo, hi in pins:
                    if lo == 0:
                        p = 1
                        for z in range(0, 3):
                            fh.write(f"{gx[max(x - p, 0)]} {gy[max(y - p, 0)]} {gx[min(x + p, X - 1) + 1]} "
                                     f"{gy[min(y + p, Y - 1) + 1]} {names[z]}\n")
                x0, y0, z0 = nodes[1]
                if z0 + 1 < 5:
                    fh.write(f"{gx[x0]} {gy[y0]} {gx[x0 + 1]} {gy[y0 + 1]} {names[z0 + 1]}\n")
            fh.write(")\n")


def self_test():
    ok = True
    d = tempfile.mkdtemp(prefix="ispd1819_")
    gx, gy, cap, trees = _toy_dump(d)
    out = os.path.join(d, "model")
    info = convert(d, os.path.join(d, "t.def"), os.path.join(d, "t.lef"), out, "toy")
    M = load_model(out)
    c1 = M["gx"] == gx and M["gy"] == gy and M["X"] == 7 and M["Y"] == 6 and M["L"] == 5
    c1 &= M["names"] == [f"Metal{z + 1}" for z in range(5)] and M["dirs"] == [0, 1, 0, 1, 0]
    c1 &= np.allclose(M["cap"], cap) and info["instantgr_input_problems"] == []
    print(f"  model: gridlines (incl. a narrow last G-cell), LEF names/directions, capacities read back: {c1}")
    ok &= c1
    # ISPD'24 files read back by the repo's independent parser (ispd25_adapter.parse_cap_auto)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ispd25_adapter import parse_cap_auto, parse_net_ispd25
    cp = parse_cap_auto(os.path.join(out, "toy.cap"))
    c2 = cp["L"] == 5 and cp["X"] == 7 and cp["Y"] == 6
    c2 &= all(np.allclose(np.asarray(cp["layers"][z]["cap"]).reshape(-1), cap[z].reshape(-1)) or
              np.allclose(np.asarray(cp["layers"][z]["cap"]).T.reshape(-1), cap[z].reshape(-1)) for z in range(1, 5))
    nets = parse_net_ispd25(os.path.join(out, "toy.net"))
    c2 &= [n["name"] for n in nets] == ["n0", "n1", "n2", "n3"] and len(nets[1]["pins"]) == 3
    c2 &= check_instantgr_inputs(os.path.join(out, "igr_in", "toy.w500.cap"), os.path.join(out, "igr_in", "toy.net")) == []
    c2 &= check_instantgr_inputs(os.path.join(out, "toy.cap"), os.path.join(out, "toy.net")) != []   # 5 layers: rejected
    print(f"  ISPD'24 .cap/.net re-parse (5-layer exact, 10-layer copy passes InstantGR's asserts): {c2}")
    ok &= c2
    # reference metrics straight from the routing trees, the way printStatistics walks them
    px, py = M["px"], M["py"]
    use = np.zeros((5, 7, 6))
    wl = vias = 0
    for nm, nodes, edges, pins in trees:
        for a, b in edges:
            (x0, y0, z0), (x1, y1, z1) = nodes[a], nodes[b]
            if z0 == z1:
                if M["dirs"][z0] == 0:
                    for x in range(min(x0, x1), max(x0, x1)):
                        use[z0, x, y0] += 1
                    wl += abs(px[x1] - px[x0])
                else:
                    for y in range(min(y0, y1), max(y0, y1)):
                        use[z0, x0, y] += 1
                    wl += abs(py[y1] - py[y0])
            else:
                vias += abs(z1 - z0)
    of = np.where((use > 0) & (use > np.maximum(cap, 0)), use - cap, 0)
    ref = dict(wirelength=int(wl // 200), vias=vias, overflow=int(of[1:].sum()), overflow_edges=int((of[1:] > 0).sum()))
    _toy_guide(d, gx, gy, trees, M["names"], M["dirs"], 7, 6)
    st = guide_to_route(M, os.path.join(d, "t.guide"), os.path.join(d, "t.route"))
    r = score_route(M, os.path.join(d, "t.route"))
    c3 = all(r[k] == v for k, v in ref.items()) and st["area_boxes"] > 0 and st["pins_unvisited"] == 0
    print(f"  guide (with padded pin patches + a wire patch) -> route -> CUGR2 metrics == tree walk {ref}: {c3}"
          f"  [got wl {r['wirelength']} vias {r['vias']} of {r['overflow']}/{r['overflow_edges']} edges]")
    ok &= c3
    # route -> guide -> route round trip keeps every wire and via
    st2 = route_to_guide(M, os.path.join(d, "t.route"), os.path.join(d, "t2.guide"))
    guide_to_route(M, os.path.join(d, "t2.guide"), os.path.join(d, "t2.route"))
    r2 = score_route(M, os.path.join(d, "t2.route"))
    c4 = all(r2[k] == r[k] for k in ("wirelength", "vias", "overflow", "overflow_edges")) and st2["boxes"] > 0
    print(f"  route -> CUGR2-style guide (patches) -> route keeps WL / vias / overflow: {c4}")
    ok &= c4
    # demand check: a single via between layers 1 and 2 at an interior G-cell
    with open(os.path.join(d, "v.route"), "w") as fh:
        fh.write("n2\n(\n3 2 1 3 2 2\n)\n")
    dem = cugr2_demand(M, os.path.join(d, "v.route"))
    e1 = 360 + 100 * 1
    want1 = e1 / (M["ey"][1] + M["ey"][2]) * 2.0                # layer 1 is vertical: edges y=1 and y=2
    c5 = abs(dem[1, 3, 1] - want1) < 1e-9 and abs(dem[1, 3, 2] - want1) < 1e-9 and dem[2].sum() > 0
    print(f"  CUGR2 via demand (minLen / (lower+higher edge) * vm on both layers): {c5}")
    ok &= c5
    # igr2route rejects padding layers
    with open(os.path.join(d, "bad.PR"), "w") as fh:
        fh.write("n2\n(\n3 2 2 3 2 6\n)\n")
    try:
        igr_to_route(M, os.path.join(d, "bad.PR"), os.path.join(d, "bad.route"))
        c6 = False
    except SystemExit:
        c6 = True
    print(f"  InstantGR route on padding layers is rejected: {c6}")
    ok &= c6
    ev = os.environ.get("ISPD24_EVALUATOR")
    if ev and os.path.exists(ev):
        e = run_evaluator(ev, os.path.join(out, "toy.cap"), os.path.join(out, "toy.net"), os.path.join(d, "t.route"))
        c7 = e.get("open_nets") == 0 and not e["evaluator_assert"] and e.get("eval_num_nets") == 4
        print(f"  official ISPD'24 evaluator accepts the toy model + converted route, 0 open nets: {c7} {e}")
        ok &= c7
    shutil.rmtree(d, ignore_errors=True)
    print("SELF-TEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=["prep", "convert", "score", "guide2route", "route2guide", "igr2route"])
    ap.add_argument("--chip")
    ap.add_argument("--bench_dir")
    ap.add_argument("--route_bin")
    ap.add_argument("--flags", default="-wsa 500 -via_cost 20 -sort 1")
    ap.add_argument("--out")
    ap.add_argument("--dump")
    ap.add_argument("--model")
    ap.add_argument("--route")
    ap.add_argument("--guide")
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--fold_padding", action="store_true",
                    help="igr2route: fold InstantGR segments on the padding layers onto real layers instead of rejecting the route")
    ap.add_argument("--json")
    ap.add_argument("--evaluator")
    ap.add_argument("--pin_patches_from")
    ap.add_argument("--self_test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    res = None
    if a.cmd == "prep":
        res = prep(a.chip, a.bench_dir, a.route_bin, a.out, a.flags)
    elif a.cmd == "convert":
        b = os.path.join(a.bench_dir, a.chip)
        res = convert(a.dump, os.path.join(b, f"{a.chip}.input.def"), os.path.join(b, f"{a.chip}.input.lef"), a.out, a.chip)
    elif a.cmd == "score":
        M = load_model(a.model)
        res = score_route(M, a.route)
    elif a.cmd == "guide2route":
        M = load_model(a.model)
        res = guide_to_route(M, a.guide, a.out)
        res.update(score_route(M, a.out))
    elif a.cmd == "route2guide":
        M = load_model(a.model)
        res = route_to_guide(M, a.route, a.out, a.pin_patches_from)
    elif a.cmd == "igr2route":
        M = load_model(a.model)
        res = igr_to_route(M, a.inp, a.out, fold=a.fold_padding)
        res.update(score_route(M, a.out))
    else:
        ap.error("need a command or --self_test")
    if a.cmd in ("score", "guide2route", "igr2route") and a.evaluator:
        mdl = a.model
        chip = [f for f in os.listdir(mdl) if f.endswith(".cap")][0][:-4]
        res.update(run_evaluator(a.evaluator, os.path.join(mdl, chip + ".cap"), os.path.join(mdl, chip + ".net"),
                                 a.out if a.cmd != "score" else a.route))
    print(json.dumps(res))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
