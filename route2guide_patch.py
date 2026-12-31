#!/usr/bin/env python3
"""Add small, DR-oriented support boxes to an ISPD'18/'19 guide.

The base guide is made by the read-only ``ispd1819_to_igr.route_to_guide``
implementation.  This file deliberately does not edit or copy that research
script: it imports it at run time, then adds one-cell boxes only.

The additions are:

* ``hot_neighbors``: four orthogonal neighbours of a routed G-cell when the
  largest incident CUGR2-demand/capacity ratio is at least the threshold;
* ``via_support``: one layer immediately below/above every routed via stack;
* ``pin_support``: one layer immediately below/above every model pin stack;
* a per-net cap on the area of all inserted boxes.

All guide boxes are represented internally as inclusive G-cell rectangles and
are written in the Dr.CU format ``xl yl xh yh MetalK``.  The new boxes are
single G-cells, so the area cap is an integer count of layer-cell boxes.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import tempfile
from collections import OrderedDict


DEFAULT_BASE_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ispd1819_to_igr.py")
MIN_ROUTING_LAYER = 1


def _load_base(path: str):
    """Load the named read-only route2guide implementation."""
    spec = importlib.util.spec_from_file_location("ispd1819_to_igr_base", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load base script: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_guide(path: str, gx, gy, names):
    """Parse a Dr.CU guide into ``OrderedDict[name] = [box, ...]``.

    A box is ``(xl, yl, xh, yh, z)`` in inclusive G-cell indices.  Parsing
    through the gridline maps catches malformed/non-grid-aligned output before
    Dr.CU sees it.
    """
    ix = {int(v): i for i, v in enumerate(gx)}
    iy = {int(v): i for i, v in enumerate(gy)}
    iz = {str(v): i for i, v in enumerate(names)}
    out = OrderedDict()
    name = None
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            t = line.split()
            if not t:
                continue
            if name is None:
                if t[0] in ("(", ")") or len(t) != 1:
                    raise ValueError(f"{path}:{lineno}: expected net name")
                name = t[0]
                if name in out:
                    raise ValueError(f"{path}:{lineno}: duplicate net {name}")
                out[name] = []
                continue
            if t[0] == "(":
                continue
            if t[0] == ")":
                if len(t) != 1:
                    raise ValueError(f"{path}:{lineno}: malformed close")
                name = None
                continue
            if len(t) != 5:
                raise ValueError(f"{path}:{lineno}: guide box needs 5 fields")
            try:
                xl, yl, xh, yh = (int(v) for v in t[:4])
                box = (ix[xl], iy[yl], ix[xh] - 1, iy[yh] - 1, iz[t[4]])
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{lineno}: invalid guide coordinate/layer") from exc
            if box[2] < box[0] or box[3] < box[1]:
                raise ValueError(f"{path}:{lineno}: empty/reversed guide box")
            out[name].append(box)
    if name is not None:
        raise ValueError(f"{path}: unterminated net {name}")
    return out


def write_guide(path: str, guides, gx, gy, names):
    """Write parsed guides in Dr.CU's five-field box format."""
    with open(path + ".part", "w") as out:
        for name, boxes in guides.items():
            out.write(f"{name}\n(\n")
            for xl, yl, xh, yh, z in boxes:
                out.write(f"{gx[xl]} {gy[yl]} {gx[xh + 1]} {gy[yh + 1]} {names[z]}\n")
            out.write(")\n")
    os.replace(path + ".part", path)


def _box_covers(box, x, y, z):
    return box[4] == z and box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _cell_covered(boxes, cell):
    x, y, z = cell
    return any(_box_covers(box, x, y, z) for box in boxes)


def _incident_ratios(M, demand, x, y, z):
    """Return demand/capacity for every positive-capacity incident edge."""
    X, Y = int(M["X"]), int(M["Y"])
    direction = int(M["dirs"][z])
    coords = []
    if direction == 0:  # horizontal edge (x,y)->(x+1,y)
        if x < X - 1:
            coords.append((x, y))
        if x > 0:
            coords.append((x - 1, y))
    elif direction == 1:  # vertical edge (x,y)->(x,y+1)
        if y < Y - 1:
            coords.append((x, y))
        if y > 0:
            coords.append((x, y - 1))
    ratios = []
    for ex, ey in coords:
        cap = float(M["cap"][z, ex, ey])
        if cap > 0:
            ratios.append(float(demand[z, ex, ey]) / cap)
    return ratios


_PINS_BY_NET = {}


def _pins_by_net(M):
    # 11 Nov 2026 fix: this table of ALL nets was rebuilt for every net (patch_guides calls _pin_cells(M, [name]) per net), which is
    # quadratic in the number of nets (hours on ispd19_test7). Built once per model now; same contents, M is not modified here.
    key = id(M)
    if key not in _PINS_BY_NET:
        _PINS_BY_NET[key] = {name: pins for _idx, name, _count, pins in M.get("nets", [])}
    return _PINS_BY_NET[key]


def _pin_cells(M, route_names):
    pins = _pins_by_net(M)
    out = []
    for name in route_names:
        for x, y, lo, hi in pins.get(name, ()):
            out.append((name, int(x), int(y), int(lo), int(hi)))
    return out


def _add_candidates(boxes, candidates, added, remaining):
    """Insert candidates in order, deduplicating and honoring the cap."""
    for cell in candidates:
        if remaining <= 0:
            break
        if cell in added or _cell_covered(boxes, cell):
            continue
        added.add(cell)
        boxes.append((cell[0], cell[1], cell[0], cell[1], cell[2]))
        remaining -= 1
    return remaining


def patch_guides(M, route_path: str, base_guides, *, neighbor_threshold=0.8,
                 neighbor_radius=1, stack_padding=1, max_added_area=128,
                 demand_neighbors=True, via_layers=True, pin_layers=True,
                 base_module=None):
    """Return ``(patched_guides, summary)`` without touching either input.

    ``base_guides`` is the parsed output of the original route2guide.  The
    summary's areas are sums of box areas in G-cell-layer units.  Existing
    boxes are never replaced; inserted boxes are always one cell by one cell.
    """
    if neighbor_threshold < 0:
        raise ValueError("neighbor_threshold must be non-negative")
    if neighbor_radius < 0 or stack_padding < 0:
        raise ValueError("neighbor_radius and stack_padding must be non-negative")
    if max_added_area < -1:
        raise ValueError("max_added_area must be -1 (unlimited) or non-negative")
    if base_module is None:
        base_module = _load_base(DEFAULT_BASE_SCRIPT)

    demand = base_module.cugr2_demand(M, route_path)
    by_net_cells = {}
    by_net_vias = {}
    # Re-read the route to assign candidates to the correct net.  A net's cap
    # must be independent from every other net's cap.
    for name, segs in base_module.iter_route(route_path):
        cells = by_net_cells.setdefault(name, set())
        vias = by_net_vias.setdefault(name, set())
        for raw in segs:
            xl, yl, zl, xh, yh, zh = base_module.norm_seg(raw)
            if zl != zh:
                cells.update((xl, yl, z) for z in range(zl, zh + 1))
                vias.add((xl, yl, zl, zh))
            else:
                for x in range(xl, xh + 1):
                    for y in range(yl, yh + 1):
                        cells.add((x, y, zl))

    X, Y, L = int(M["X"]), int(M["Y"]), int(M["L"])
    route_names = list(by_net_cells)
    patched = OrderedDict()
    per_net = OrderedDict()
    total_base_area = total_added_area = 0
    for name, original in base_guides.items():
        boxes = list(original)
        patched[name] = boxes
        base_area = sum((b[2] - b[0] + 1) * (b[3] - b[1] + 1) for b in original)
        total_base_area += base_area
        added = set()
        counts = OrderedDict((key, 0) for key in ("pin_support", "via_support", "hot_neighbors"))
        requested = OrderedDict((key, 0) for key in counts)
        remaining = math.inf if max_added_area == -1 else max_added_area

        def add_category(key, candidates):
            nonlocal remaining
            unique = []
            seen = set()
            for c in candidates:
                if c not in seen:
                    unique.append(c)
                    seen.add(c)
            requested[key] = sum(1 for c in unique if c not in added and not _cell_covered(boxes, c))
            before = len(added)
            remaining = _add_candidates(boxes, unique, added, remaining)
            counts[key] += len(added) - before

        if pin_layers:
            candidates = []
            for _pname, x, y, lo, hi in _pin_cells(M, [name]):
                for delta in range(1, stack_padding + 1):
                    for z in (lo - delta, hi + delta):
                        if 0 <= z < L:
                            candidates.append((x, y, z))
            add_category("pin_support", candidates)

        if via_layers:
            candidates = []
            for x, y, lo, hi in sorted(by_net_vias.get(name, ())):
                for delta in range(1, stack_padding + 1):
                    for z in (lo - delta, hi + delta):
                        if 0 <= z < L:
                            candidates.append((x, y, z))
            add_category("via_support", candidates)

        if demand_neighbors and neighbor_radius > 0:
            candidates = []
            for x, y, z in sorted(by_net_cells.get(name, ())):
                ratios = _incident_ratios(M, demand, x, y, z) if z >= MIN_ROUTING_LAYER else []
                if z < 0 or z >= L or not ratios or max(ratios) < neighbor_threshold:
                    continue
                for radius in range(1, neighbor_radius + 1):
                    for dx, dy in ((-radius, 0), (radius, 0), (0, -radius), (0, radius)):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < X and 0 <= ny < Y:
                            candidates.append((nx, ny, z))
            add_category("hot_neighbors", candidates)

        added_area = len(added)
        total_added_area += added_area
        per_net[name] = {
            "base_area": base_area,
            "added_area": added_area,
            "final_area": base_area + added_area,
            "requested": dict(requested),
            "inserted": dict(counts),
            "cap": max_added_area,
        }

    # A route can contain a net absent from a supplied base guide.  It is safer
    # to fail than to emit an apparently valid but incomplete guide.
    missing = [name for name in route_names if name not in patched]
    if missing:
        raise ValueError("base guide is missing route net(s): " + ", ".join(missing[:8]))
    category_names = ("pin_support", "via_support", "hot_neighbors")
    inserted_total = {key: sum(v["inserted"][key] for v in per_net.values()) for key in category_names}
    requested_total = {key: sum(v["requested"][key] for v in per_net.values()) for key in category_names}
    summary = {
        "base_area": total_base_area,
        "added_area": total_added_area,
        "final_area": total_base_area + total_added_area,
        "area_delta": total_added_area,
        "area_ratio": ((total_base_area + total_added_area) / total_base_area
                       if total_base_area else None),
        "requested": requested_total,
        "inserted": inserted_total,
        "nets": len(patched),
        "per_net": per_net,
        "settings": {
            "neighbor_threshold": neighbor_threshold,
            "neighbor_radius": neighbor_radius,
            "stack_padding": stack_padding,
            "max_added_area": max_added_area,
            "demand_neighbors": demand_neighbors,
            "via_layers": via_layers,
            "pin_layers": pin_layers,
        },
    }
    return patched, summary


def _validate_output(path, M):
    parsed = parse_guide(path, M["gx"], M["gy"], M["names"])
    if not parsed:
        raise ValueError(f"{path}: no guide nets")
    return {"nets": len(parsed), "boxes": sum(len(v) for v in parsed.values())}


def build(args):
    base = _load_base(args.base_script)
    M = base.load_model(args.model)
    temp = None
    base_path = args.base_guide
    try:
        if base_path is None:
            temp = tempfile.TemporaryDirectory(prefix="route2guide_patch_")
            base_path = os.path.join(temp.name, "base.guide")
            base.route_to_guide(M, args.route, base_path, args.pin_patches_from)
        base_guides = parse_guide(base_path, M["gx"], M["gy"], M["names"])
        patched, summary = patch_guides(
            M, args.route, base_guides,
            neighbor_threshold=args.neighbor_threshold,
            neighbor_radius=args.neighbor_radius,
            stack_padding=args.stack_padding,
            max_added_area=args.max_added_area,
            demand_neighbors=not args.no_demand_neighbors,
            via_layers=not args.no_via_layers,
            pin_layers=not args.no_pin_layers,
            base_module=base,
        )
        summary["input_guide"] = os.path.abspath(base_path)
        summary["output_guide"] = os.path.abspath(args.out)
        summary["dry_run"] = bool(args.dry_run)
        if not args.dry_run:
            write_guide(args.out, patched, M["gx"], M["gy"], M["names"])
            summary["parse_check"] = _validate_output(args.out, M)
        else:
            summary["parse_check"] = {"would_write": True,
                                       "nets": len(patched),
                                       "boxes": sum(len(v) for v in patched.values())}
        return summary
    finally:
        if temp is not None:
            temp.cleanup()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="ispd1819_to_igr model directory")
    ap.add_argument("--route", required=True, help="G-cell route")
    ap.add_argument("--out", required=True, help="patched Dr.CU guide")
    ap.add_argument("--pin_patches_from", help="native CUGR2 guide passed to the base route2guide")
    ap.add_argument("--base_guide", help="use this existing base guide instead of generating one")
    ap.add_argument("--base_script", default=DEFAULT_BASE_SCRIPT,
                    help="read-only ispd1819_to_igr.py used for model/route2guide functions")
    ap.add_argument("--neighbor_threshold", type=float, default=0.8,
                    help="minimum max incident CUGR2 demand/capacity ratio; default 0.8")
    ap.add_argument("--neighbor_radius", type=int, default=1,
                    help="orthogonal G-cell radius for hot-neighbor boxes; default 1")
    ap.add_argument("--stack_padding", type=int, default=1,
                    help="layers immediately below/above pin/via stacks; default 1")
    ap.add_argument("--max_added_area", type=int, default=128,
                    help="per-net added layer-cell area cap; -1 means unlimited; default 128")
    ap.add_argument("--no_demand_neighbors", action="store_true")
    ap.add_argument("--no_via_layers", action="store_true")
    ap.add_argument("--no_pin_layers", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="do not write --out; print the patch summary")
    ap.add_argument("--json", help="also write the summary JSON")
    args = ap.parse_args(argv)
    result = build(args)
    print(json.dumps(result, indent=2, sort_keys=False))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(result, fh, indent=2)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
