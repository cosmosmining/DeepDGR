#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
visualize_heatmap_v3.py
=======================
Improved heatmap for CUGR2 output with:
  * WHITE for slack (<= 0), BLACK for peak overflow, red gradient between
  * Pixel DILATION so isolated overflow edges show up at zoomed-out view
  * Optional SEVERITY FILTER to hide near-zero overflows (often noise)
  * Optional LOG-SCALE colormap for long-tailed distributions

USAGE
-----
  # Default: dilate by 3x3 kernel, show all overflows
  python3 visualize_heatmap_v3.py --dir <diag_dir> --out <out> --format png

  # Hide small-magnitude overflows (noise) — only keep overflow >= 0.5
  python3 visualize_heatmap_v3.py --dir <diag_dir> --out <out> \\
         --format png --min_overflow 0.5

  # Aggressive dilation for huge grids like ispd19_test9
  python3 visualize_heatmap_v3.py --dir <diag_dir> --out <out> \\
         --format png --dilate 7 --min_overflow 0.1

  # Log-scale colormap (useful if max overflow >> typical overflow)
  python3 visualize_heatmap_v3.py --dir <diag_dir> --out <out> \\
         --format png --log_scale
"""
import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm


def make_congestion_cmap():
    """
    White (slack) -> pink -> red -> dark red -> black (worst).
    """
    colors = [
        (0.00, (1.00, 1.00, 1.00)),   # white
        (0.02, (1.00, 0.93, 0.88)),   # pale pink
        (0.15, (1.00, 0.75, 0.60)),   # light salmon
        (0.35, (1.00, 0.40, 0.25)),   # coral red
        (0.55, (0.85, 0.10, 0.05)),   # strong red
        (0.75, (0.50, 0.02, 0.02)),   # dark red
        (1.00, (0.00, 0.00, 0.00)),   # black
    ]
    return LinearSegmentedColormap.from_list('congestion', colors, N=256)


def load_heatmap(path):
    """Parse CUGR2's heatmap.txt format."""
    with open(path) as f:
        hdr = f.readline().split()
        n_layers = int(hdr[0])
        x_size = int(hdr[1])
        y_size = int(hdr[2])
        layer_names, heatmaps = [], []
        for _ in range(n_layers):
            name = f.readline().strip()
            layer_names.append(name)
            grid = np.zeros((y_size, x_size), dtype=np.float32)
            for y in range(y_size):
                row = f.readline().split()
                if len(row) < x_size:
                    row += ['0'] * (x_size - len(row))
                grid[y, :] = [float(v) for v in row[:x_size]]
            heatmaps.append(grid)
    return n_layers, x_size, y_size, layer_names, heatmaps


def dilate_grid(grid, kernel_size):
    """
    Maximum-filter dilation: each cell becomes the max of its kernel_size
    neighborhood. Makes sparse overflow pixels visible at zoomed-out view.
    Uses scipy if available, else a pure-numpy fallback.
    """
    if kernel_size <= 1:
        return grid
    try:
        from scipy.ndimage import maximum_filter
        return maximum_filter(grid, size=kernel_size, mode='constant', cval=-9999)
    except ImportError:
        # Pure-numpy fallback (slower but no dependency)
        out = grid.copy()
        r = kernel_size // 2
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy == 0 and dx == 0:
                    continue
                shifted = np.roll(np.roll(grid, dy, axis=0), dx, axis=1)
                # Don't let wrapped values contaminate edges
                if dy > 0:
                    shifted[:dy, :] = -9999
                elif dy < 0:
                    shifted[dy:, :] = -9999
                if dx > 0:
                    shifted[:, :dx] = -9999
                elif dx < 0:
                    shifted[:, dx:] = -9999
                out = np.maximum(out, shifted)
        return out


def render_layer(grid, title, out_path, vmax=None, dilate=3,
                 min_overflow=0.0, log_scale=False, dpi=150):
    """Render a single layer."""
    # Stats before any transformation
    raw_pos = grid[grid > 0]
    n_overflow_raw = int((grid > 0).sum())
    max_raw = float(raw_pos.max()) if raw_pos.size else 0.0

    # Apply severity filter: zero-out anything <= min_overflow
    if min_overflow > 0:
        filtered = np.where(grid > min_overflow, grid, 0.0)
    else:
        filtered = np.where(grid > 0, grid, 0.0)

    # Dilate so sparse pixels show up at zoom-out
    display = dilate_grid(filtered, dilate)
    display = np.where(display > 0, display, 0.0)

    # Auto-scale vmax from raw positive values (pre-filter) to preserve meaning
    if vmax is None:
        if raw_pos.size > 0:
            vmax = float(np.percentile(raw_pos, 99))
            if vmax < 0.5:
                vmax = max(0.5, max_raw)
        else:
            vmax = 1.0

    # Figure sizing
    ys, xs = display.shape
    min_fs = 8
    scale = 0.015
    fig_w = max(xs * scale, min_fs)
    fig_h = max(ys * scale, min_fs)
    if max(fig_w, fig_h) > 30:
        ratio = 30.0 / max(fig_w, fig_h)
        fig_w *= ratio
        fig_h *= ratio

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    cmap = make_congestion_cmap()

    if log_scale and display.max() > 0:
        vmin_log = max(0.001, min_overflow if min_overflow > 0 else 0.01)
        display_for_log = np.where(display > 0, display, vmin_log / 10)
        im = ax.imshow(display_for_log, cmap=cmap,
                       norm=LogNorm(vmin=vmin_log, vmax=max(vmax, vmin_log * 10)),
                       interpolation='nearest', origin='lower')
    else:
        im = ax.imshow(display, cmap=cmap, vmin=0, vmax=vmax,
                       interpolation='nearest', origin='lower')

    # Summary in title
    n_shown = int((filtered > 0).sum())
    filter_note = f" (≥{min_overflow})" if min_overflow > 0 else ""
    ax.set_title(
        f"{title}   raw overflow edges = {n_overflow_raw}"
        f"{f', shown = {n_shown}' + filter_note if min_overflow > 0 else ''}"
        f"   max = {max_raw:.2f}   (dilate={dilate})",
        fontsize=11)
    ax.set_xlabel('x (gcell)')
    ax.set_ylabel('y (gcell)')

    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label('Overflow (demand − capacity)', fontsize=10)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def render_aggregate(heatmaps, names, out_path, vmax=None, dilate=3,
                     min_overflow=0.0, log_scale=False, dpi=150):
    """Produce a single combined view: max over all layers."""
    if not heatmaps:
        return
    stacked = np.stack(heatmaps, axis=0)
    agg = stacked.max(axis=0)
    render_layer(agg, "ALL LAYERS (max over layers)", out_path,
                 vmax=vmax, dilate=dilate, min_overflow=min_overflow,
                 log_scale=log_scale, dpi=dpi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='input')
    ap.add_argument('--dir')
    ap.add_argument('--out', required=True)
    ap.add_argument('--vmax', type=float, default=None)
    ap.add_argument('--dilate', type=int, default=3,
                    help='Max-filter kernel size for pixel dilation (odd number; 1=off)')
    ap.add_argument('--min_overflow', type=float, default=0.0,
                    help='Hide overflows below this magnitude (filter noise)')
    ap.add_argument('--log_scale', action='store_true',
                    help='Use log colormap instead of linear')
    ap.add_argument('--format', default='png', choices=['pdf', 'png'])
    ap.add_argument('--dpi', type=int, default=150)
    ap.add_argument('--skip_empty', action='store_true',
                    help='Skip layers with no overflows')
    args = ap.parse_args()

    if args.input:
        heatmap_path = args.input
    elif args.dir:
        heatmap_path = os.path.join(args.dir, 'heatmap.txt')
    else:
        print("Error: need --in or --dir", file=sys.stderr)
        sys.exit(1)

    if not os.path.isfile(heatmap_path):
        print(f"Error: {heatmap_path} not found", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)

    print(f"[+] Loading {heatmap_path}")
    n_layers, xs, ys, names, grids = load_heatmap(heatmap_path)
    print(f"[+] Grid: {xs} x {ys}, {n_layers} layers, dilate={args.dilate}, "
          f"min_overflow={args.min_overflow}")

    for i, (name, grid) in enumerate(zip(names, grids)):
        of_count = int((grid > 0).sum())
        max_of = float(grid[grid > 0].max()) if (grid > 0).any() else 0.0
        if args.skip_empty and of_count == 0:
            print(f"[+] Layer {i} ({name}): 0 overflow, skipping")
            continue
        print(f"[+] Layer {i} ({name}): {of_count} overflow edges, max={max_of:.3f}")
        out_file = os.path.join(args.out, f"heatmap_{i}_{name.replace(' ','_')}.{args.format}")
        render_layer(grid, name, out_file, vmax=args.vmax,
                     dilate=args.dilate, min_overflow=args.min_overflow,
                     log_scale=args.log_scale, dpi=args.dpi)
        print(f"    → {out_file}")

    # Aggregate across layers
    agg_file = os.path.join(args.out, f"heatmap_ALL.{args.format}")
    render_aggregate(grids, names, agg_file, vmax=args.vmax,
                     dilate=args.dilate, min_overflow=args.min_overflow,
                     log_scale=args.log_scale, dpi=args.dpi)
    print(f"[+] Aggregate (max over layers): {agg_file}")
    print(f"[+] Done.")


if __name__ == '__main__':
    main()
