#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_synthetic_v2.py — capacity-domain randomized synthetic benchmarks
("e2e_v2"; see FASTDGR_PROPOSAL.md §4).

Why: e2e_v1 packs randomize PIN positions only — the capacity field is
always the template's.  The test10 transfer failure was a capacity-
distribution shift (flat channels; experiments/opt_v2/DIAG_TEST10.md), i.e.
exactly the axis the training data never varied.  v2 composes seeded
transforms of the per-layer capacity maps ON TOP of the same bounded pin
randomization, producing training data that covers congestion regimes the
six ISPD templates do not:

    smooth    coarse k x k U(1±a) multiplicative field, bilinear-upsampled
    blockage  random rectangles, cap x U(lo,hi), lowest layers only (macros)
    flatten   cap <- mean + alpha*(cap - mean)   (synthetic test10s)
    scale     global x U(0.85, 1.15)             (utilization sweep)

Each pack also gets a difficulty label (random-init DGR objective via
imf_field.DGRField, optional) recorded in the manifest for curriculum
sampling.  Output format/layout identical to e2e_v1
(<output_root>/<bench>/e2e_v2_sNNNN.pt + shared static_<bench>.pt), so
imf_train.py consumes it unchanged.

NEW file; generate_e2e_graphs / imf_field are imported READ-ONLY.

Usage:
  python3 generate_synthetic_v2.py generate \
      --template cu-gr-2/run/ispd18_test5_metal5.pt \
      --output_root <data dir>/e2e_v2 \
      --n 50 --probe_difficulty --device 0
  python3 generate_synthetic_v2.py inspect <pack.pt>
"""

import argparse
import csv
import gc
import json
import os
import time

import numpy as np
import torch

import generate_e2e_graphs as g          # read-only: make_variant, build_pack


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ════════════════════════════════════════════════════════════════════════
#  Capacity transforms (pure functions over a list of 2-D layer tensors)
# ════════════════════════════════════════════════════════════════════════

def _bilinear_field(rng: np.random.RandomState, shape, k: int, amp: float):
    """Smooth multiplicative field in [1-amp, 1+amp], shape (H, W)."""
    coarse = torch.tensor(
        1.0 + amp * (2.0 * rng.rand(k, k) - 1.0), dtype=torch.float32)
    f = torch.nn.functional.interpolate(
        coarse.unsqueeze(0).unsqueeze(0), size=shape,
        mode="bilinear", align_corners=True)
    return f[0, 0]


def t_smooth(layers, rng, params=None):
    p = params or {"k": int(rng.randint(3, 9)),
                   "amp": float(rng.uniform(0.1, 0.3))}
    for i, lay in enumerate(layers):
        layers[i] = lay * _bilinear_field(rng, tuple(lay.shape),
                                          p["k"], p["amp"])
    return layers, p


def t_blockage(layers, rng, params=None):
    H, W = layers[0].shape
    if params is None:
        n_rect = int(rng.randint(1, 5))
        rects = []
        for _ in range(n_rect):
            w = max(2, int(rng.uniform(0.04, 0.18) * H))
            h = max(2, int(rng.uniform(0.04, 0.18) * W))
            x0 = int(rng.randint(0, max(1, H - w)))
            y0 = int(rng.randint(0, max(1, W - h)))
            rects.append((x0, y0, w, h, float(rng.uniform(0.0, 0.35))))
        params = {"rects": rects,
                  "layer_frac": float(rng.uniform(0.3, 1.0))}
    n_low = max(1, int(round(params["layer_frac"] * len(layers))))
    for i in range(n_low):
        for (x0, y0, w, h, fac) in params["rects"]:
            layers[i][x0:x0 + w, y0:y0 + h] = \
                layers[i][x0:x0 + w, y0:y0 + h] * fac
    return layers, params


def t_flatten(layers, rng, params=None):
    # alpha is LOG-uniform on [0.05, 1]: uniform sampling makes the small-α
    # (test10-like flat-channel) regime too rare — measured min std over 40
    # draws was 3.55 (α~U(0.1,1)) and 2.95 (α~U(0.05,1)) on test5, vs
    # test10's base std 0.898.  Log-uniform puts ~23% of flatten draws at
    # α<0.1, covering the regime.  (experiments/synth_v2/capacity_coverage.py)
    p = params or {"alpha": float(np.exp(rng.uniform(np.log(0.05), 0.0)))}
    for i, lay in enumerate(layers):
        m = lay.mean()
        layers[i] = m + p["alpha"] * (lay - m)
    return layers, p


def t_scale(layers, rng, params=None):
    p = params or {"gamma": float(rng.uniform(0.85, 1.15))}
    for i, lay in enumerate(layers):
        layers[i] = lay * p["gamma"]
    return layers, p


TRANSFORMS = {"smooth": (t_smooth, 0.7), "blockage": (t_blockage, 0.5),
              "flatten": (t_flatten, 0.35), "scale": (t_scale, 0.7)}


def randomize_capacity(variant, rng: np.random.RandomState,
                       enabled, p_identity=0.1):
    """Apply a random composition of transforms to BOTH direction stacks of
    variant['region3D'].cap_mat_3D, in place.  Returns the applied-params
    record.  Capacities are clamped at >= 0."""
    applied = {}
    if rng.rand() < p_identity:
        return applied                                # pure pin-variant anchor
    r3d = variant["region3D"]
    # cap_mat_3D is a TUPLE (hor_layers, ver_layers) in real templates —
    # work on copies and reassign the attribute once (type-agnostic).
    stacks = [[t.float().clone() for t in r3d.cap_mat_3D[d]] for d in (0, 1)]
    for name in enabled:
        fn, prob = TRANSFORMS[name]
        if rng.rand() >= prob:
            continue
        params = None
        for d in (0, 1):                              # same params both dirs
            stacks[d], params = fn(stacks[d], rng, params)
        applied[name] = params
    r3d.cap_mat_3D = [[t.clamp_min(0.0) for t in stacks[0]],
                      [t.clamp_min(0.0) for t in stacks[1]]]
    return applied


def capacity_stats(variant):
    r3d = variant["region3D"]
    out = {}
    for d, tag in ((0, "hor"), (1, "ver")):
        cap = torch.stack([t.float() for t in r3d.cap_mat_3D[d]]).sum(0)
        out[f"{tag}_mean"] = float(cap.mean())
        out[f"{tag}_std"] = float(cap.std())
    return out


# ════════════════════════════════════════════════════════════════════════
#  Difficulty probe (random-init DGR objective on the finished pack)
# ════════════════════════════════════════════════════════════════════════

def probe_difficulty(pack, device, seed=0):
    try:
        from imf_field import DGRField                # read-only
        field = DGRField(pack, device=device)
        gen = (torch.Generator(device=device).manual_seed(seed)
               if str(device).startswith("cuda")
               else torch.Generator().manual_seed(seed))
        z = field.init(gen)
        ev = field.evaluate(z, 4.0, 0.5)
        return {f"diff_{k}": float(v) for k, v in ev.items()
                if isinstance(v, (int, float))}
    except Exception as e:                            # pragma: no cover
        log(f"    difficulty probe failed: {e}")
        return {"diff_error": str(e)[:80]}


# ════════════════════════════════════════════════════════════════════════
#  Generation loop (create-one / save-one / delete-one)
# ════════════════════════════════════════════════════════════════════════

def used_gb(root):
    total = 0
    for dp, _dn, fns in os.walk(root):
        for fn in fns:
            try:
                total += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return total / 2**30


def cmd_generate(args):
    bench = os.path.basename(args.template).rsplit(".", 1)[0]
    out_dir = os.path.join(args.output_root, bench)
    os.makedirs(out_dir, exist_ok=True)
    manifest = os.path.join(args.output_root, "e2e_v2_manifest.csv")
    enabled = [t.strip() for t in args.transforms.split(",") if t.strip()]
    for t in enabled:
        assert t in TRANSFORMS, f"unknown transform {t}"

    log(f"template: {args.template}")
    template = torch.load(args.template, map_location="cpu")
    device = (f"cuda:{args.device}" if torch.cuda.is_available()
              and args.probe_difficulty else "cpu")

    done = 0
    for k in range(args.n):
        seed = args.base_seed + k
        fname = f"e2e_v2_s{seed:04d}.pt"
        fpath = os.path.join(out_dir, fname)
        if os.path.exists(fpath) and not args.overwrite:
            log(f"[{k+1}/{args.n}] {fname} exists — skip")
            continue
        gb = used_gb(args.output_root)
        if gb > args.max_total_gb:
            log(f"quota guard: {gb:.1f} GB > {args.max_total_gb} GB — stop")
            break

        t0 = time.time()
        rng = np.random.RandomState(seed * 9973 + 7)
        variant = g.make_variant(template, seed, rand_mode=args.rand_mode,
                                 window=args.window,
                                 window_frac=args.window_frac,
                                 net_frac=args.net_frac)
        applied = randomize_capacity(variant, rng, enabled,
                                     p_identity=args.p_identity)
        cstats = capacity_stats(variant)
        log(f"[{k+1}/{args.n}] seed {seed}: transforms="
            f"{list(applied.keys()) or ['identity']} "
            f"hor_std {cstats['hor_std']:.3f}")

        pack, stats = g.build_pack_from_results(
            variant, benchmark=bench, pattern_level=args.pattern_level,
            extra_meta={"generator": "e2e_v2", "seed": seed,
                        "rand_mode": args.rand_mode,
                        "net_frac": args.net_frac,
                        "transforms": json.dumps(applied), **cstats},
            share_static_dir=out_dir)
        diff = (probe_difficulty(pack, device, seed)
                if args.probe_difficulty else {})
        pack["metadata"].update(diff)
        torch.save(pack, fpath)
        size_mb = os.path.getsize(fpath) / 2**20
        elapsed = time.time() - t0

        row = {"file": os.path.join(bench, fname), "benchmark": bench,
               "seed": seed, "rand_mode": args.rand_mode,
               "net_frac": args.net_frac,
               "transforms": json.dumps(applied), **cstats, **stats, **diff,
               "size_mb": round(size_mb, 1), "elapsed_s": round(elapsed, 1)}
        new = not os.path.exists(manifest)
        with open(manifest, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=sorted(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)
        log(f"    saved {fname} ({size_mb:.0f} MB, {elapsed:.0f}s)")
        done += 1
        del variant, pack
        gc.collect()
    log(f"done: {done} new packs in {out_dir}; manifest: {manifest}")


def cmd_inspect(args):
    pack = torch.load(args.path, map_location="cpu")
    print(json.dumps(pack.get("metadata", {}), indent=2, default=str))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("generate")
    p.add_argument("--template", required=True)
    p.add_argument("--output_root", required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--base_seed", type=int, default=0)
    p.add_argument("--rand_mode", default="translate")
    p.add_argument("--window", type=int, default=-1)
    p.add_argument("--window_frac", type=float, default=0.02)
    p.add_argument("--net_frac", type=float, default=1.0)
    p.add_argument("--pattern_level", type=int, default=1)
    p.add_argument("--transforms", default="smooth,blockage,flatten,scale")
    p.add_argument("--p_identity", type=float, default=0.1,
                   help="prob. of a pure pin-variant (no capacity change)")
    p.add_argument("--probe_difficulty", action="store_true")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--max_total_gb", type=float, default=150.0)
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("inspect")
    p.add_argument("path")

    args = ap.parse_args()
    if args.cmd == "generate":
        cmd_generate(args)
    else:
        cmd_inspect(args)


if __name__ == "__main__":
    main()
