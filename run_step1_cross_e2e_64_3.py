#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_step1_cross_e2e_64_3.py
===========================
Step 1 Experiment — GNN (hidden=64, layers=3) Cross-Benchmark + E2E

Uses GraphSAGE-based GNN with (hidden=64, layers=3) — larger than previous
configs (32-2 / 16-3).

Cross-benchmark = train on ALL OTHER benchmarks, test on target.
E2E = end-to-end fine-tuning of supervised GNN through DGR.

Target selection (one easy, one hard):
  EASY: ispd18_test5_metal5   (619×613 grid, ~72k nets)
  HARD: ispd19_test8_metal5   (1202×1138 grid, ~large)

For each target × seed:
  Step 0: Ensure graphs + teachers for all benchmarks
  Step 1: Cross-benchmark supervised GNN (train on others, test on target)
  Step 2: E2E fine-tuning (deepdgr_e2e.py)
  Step 3: DGR with E2E warmstart → CUGR2 → heatmap
  Step 4: (comparison) DGR with supervised-only warmstart → CUGR2

Final: summary TSV at experiments/step1_cross_e2e_64_3_summary.tsv

USAGE:
  cd <repo root>

  # Default: easy + hard, 3 seeds
  python3 run_step1_cross_e2e_64_3.py --seeds 3 --gnn_device cuda:0 --e2e_device cuda:1

  # Just the easy benchmark
  python3 run_step1_cross_e2e_64_3.py --targets ispd18_test5_metal5 --seeds 2

  # Background:
  nohup python3 -u run_step1_cross_e2e_64_3.py --seeds 3 \
      --gnn_device cuda:0 --e2e_device cuda:1 \
      > step1_cross_e2e.log 2>&1 &
"""
import argparse
import os
import sys
import time

# ── Detect DGR_DIR from this script's own location (works on any host) ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("DGR_DIR", SCRIPT_DIR)
os.chdir(SCRIPT_DIR)  # also fix CWD for SLURM jobs
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from step1_utils import (
    DGR_DIR, ALL_BENCHES, GRID_DIMS,
    log, run_cmd, short_name,
    ensure_graph, ensure_teacher,
    find_guide, run_cugr2_with_guide,
    snapshot_diagnostics, generate_heatmap,
    parse_cugr2_log,
    write_summary_tsv, print_summary_tsv,
    LOG_ROOT, DIAG_ROOT, MODEL_DIR,
)

# ── GNN config ────────────────────────────────────────────────────────
HIDDEN = 64
LAYERS = 3
GNN_EPOCHS = 5000
GNN_LR = 0.003
E2E_ITER = 5000
E2E_LR = 0.005
DGR_ITER = 2000

# ── Default targets ───────────────────────────────────────────────────
DEFAULT_TARGETS = [
    "ispd18_test5_metal5",   # easy
    "ispd19_test8_metal5",   # hard
]


def run_cross_e2e_one(target, seed, all_graphs, all_teachers,
                       gnn_device, e2e_device, dgr_device):
    """
    Cross-benchmark GNN(64,3) + E2E for one target × one seed.

    Args:
        target:       target benchmark name
        seed:         seed index (for labeling — randomness is implicit)
        all_graphs:   dict { bench_name: graph_path }
        all_teachers: dict { bench_name: teacher_path }
        gnn_device:   e.g. "cuda:0"
        e2e_device:   e.g. "cuda:1"
        dgr_device:   e.g. "0"

    Returns result dict.
    """
    sname = short_name(target)
    label_base = f"CROSS64_3_{sname}_s{seed}"

    result = {
        "label": label_base,
        "benchmark": target,
        "seed": seed,
        "hidden": HIDDEN,
        "layers": LAYERS,
        # Supervised GNN
        "sup_wirelength": None, "sup_via_count": None,
        "sup_overflow": None, "sup_max_overflow": None,
        "sup_dgr_time": 0, "sup_cugr2_time": 0,
        # E2E
        "e2e_wirelength": None, "e2e_via_count": None,
        "e2e_overflow": None, "e2e_max_overflow": None,
        "e2e_train_time": 0, "e2e_dgr_time": 0, "e2e_cugr2_time": 0,
        # Other
        "gnn_train_time": 0, "heatmap_time": 0, "status": "FAIL",
    }

    log(f"\n{'─'*60}")
    log(f"  {label_base}: target={target}")
    log(f"{'─'*60}")

    # ── Determine train set (all benchmarks except target) ──────────────
    train_benches = [b for b in ALL_BENCHES if b != target]
    train_graphs = []
    train_teachers = []
    for b in train_benches:
        if b in all_graphs and b in all_teachers:
            train_graphs.append(all_graphs[b])
            train_teachers.append(all_teachers[b])
        else:
            log(f"    WARN: skipping train bench {b} — missing graph or teacher")

    if not train_graphs:
        log(f"    ERROR: no training benchmarks available")
        return result

    test_graph = all_graphs.get(target)
    test_teacher = all_teachers.get(target)
    if not test_graph or not test_teacher:
        log(f"    ERROR: target graph or teacher missing")
        return result

    # ── File paths ──────────────────────────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    sup_warmstart = os.path.join(DGR_DIR, f"{label_base}_sup_warmstart.npz")
    sup_model = os.path.join(MODEL_DIR, f"{label_base}_sup_model.pth")
    e2e_gnn = os.path.join(MODEL_DIR, f"{label_base}_e2e_gnn.pth")
    e2e_warmstart = os.path.join(DGR_DIR, f"{label_base}_e2e_warmstart.npz")
    e2e_log_csv = os.path.join(DGR_DIR, f"{label_base}_e2e_log.csv")

    # ── Step 1: Cross-benchmark supervised GNN training ─────────────────
    if not os.path.isfile(sup_model):
        train_graphs_str = " ".join(train_graphs)
        train_teachers_str = " ".join(train_teachers)

        cmd = (
            f"python3 deepdgr_gnn_multi.py"
            f" --train_graphs {train_graphs_str}"
            f" --train_targets {train_teachers_str}"
            f" --test_graph {test_graph}"
            f" --test_target {test_teacher}"
            f" --hidden {HIDDEN} --layers {LAYERS}"
            f" --epochs {GNN_EPOCHS} --lr {GNN_LR}"
            f" --export_dgr {sup_warmstart}"
            f" --save_model {sup_model}"
            f" --device {gnn_device} --log_every 500 --normalize 1"
        )
        ok, dur = run_cmd(cmd, f"Cross-bench GNN [{label_base}]", cwd=DGR_DIR)
        result["gnn_train_time"] = dur
        if not ok:
            log(f"    GNN training FAILED")
            # Fallback: try hidden=32, layers=2
            log(f"    FALLBACK: trying hidden=32 layers=2")
            sup_warmstart_fb = sup_warmstart.replace("CROSS64_3", "CROSS32_2")
            sup_model_fb = sup_model.replace("CROSS64_3", "CROSS32_2")
            cmd_fb = (
                f"python3 deepdgr_gnn_multi.py"
                f" --train_graphs {train_graphs_str}"
                f" --train_targets {train_teachers_str}"
                f" --test_graph {test_graph}"
                f" --test_target {test_teacher}"
                f" --hidden 32 --layers 2"
                f" --epochs {GNN_EPOCHS} --lr {GNN_LR}"
                f" --export_dgr {sup_warmstart}"
                f" --save_model {sup_model}"
                f" --device {gnn_device} --log_every 500 --normalize 1"
            )
            ok2, dur2 = run_cmd(cmd_fb, f"Cross-bench GNN FALLBACK [{label_base}]",
                                cwd=DGR_DIR)
            result["gnn_train_time"] += dur2
            result["hidden"] = 32
            result["layers"] = 2
            if not ok2:
                return result
    else:
        log(f"    Sup model cached: {sup_model}")

    # ── Step 2: DGR with supervised warmstart → CUGR2 ───────────────────
    sup_dgr_npz = os.path.join(DGR_DIR, f"{label_base}_sup_dgr.npz")
    sup_label = f"{label_base}_sup"

    if not os.path.isfile(sup_dgr_npz):
        data_path = os.path.join(DGR_DIR, f"{target}.pt")
        cmd = (
            f"python3 main_stochastic.py"
            f" --data_path {data_path}"
            f" --warmstart_file {sup_warmstart}"
            f" --save_target {sup_dgr_npz}"
            f" --output_name {sup_label}"
            f" --iter {DGR_ITER} --pattern_level 1 --device {dgr_device}"
        )
        ok, dur = run_cmd(cmd, f"DGR sup-warmstart [{sup_label}]", cwd=DGR_DIR)
        result["sup_dgr_time"] = dur
        if not ok:
            log(f"    DGR with sup warmstart FAILED")
    else:
        log(f"    Sup DGR cached")

    # CUGR2 for supervised-only
    guide = find_guide(sup_label)
    if guide:
        gr_log = os.path.join(LOG_ROOT, f"{sup_label}_cugr2.log")
        os.makedirs(LOG_ROOT, exist_ok=True)
        if not os.path.isfile(gr_log) or os.path.getsize(gr_log) == 0:
            metrics, dur = run_cugr2_with_guide(target, sup_label, guide, gr_log)
            result["sup_cugr2_time"] = dur
            if metrics:
                result["sup_wirelength"] = metrics.get("wirelength")
                result["sup_via_count"] = metrics.get("via_count")
                result["sup_overflow"] = metrics.get("overflow")
                result["sup_max_overflow"] = metrics.get("max_overflow")
                diag_dir = snapshot_diagnostics(sup_label)
                generate_heatmap(sup_label, diag_dir)
        else:
            metrics = parse_cugr2_log(gr_log)
            result["sup_wirelength"] = metrics.get("wirelength")
            result["sup_via_count"] = metrics.get("via_count")
            result["sup_overflow"] = metrics.get("overflow")
            result["sup_max_overflow"] = metrics.get("max_overflow")

    # ── Step 3: E2E fine-tuning ─────────────────────────────────────────
    if not os.path.isfile(sup_model):
        log(f"    SKIP E2E — no sup model")
    elif not os.path.isfile(e2e_gnn):
        actual_hidden = result.get("hidden", HIDDEN)
        actual_layers = result.get("layers", LAYERS)
        data_path = os.path.join(DGR_DIR, f"{target}.pt")
        cmd = (
            f"python3 deepdgr_e2e.py"
            f" --data_path {data_path}"
            f" --graph_path {test_graph}"
            f" --dgr_dir {DGR_DIR}"
            f" --load_gnn {sup_model}"
            f" --gnn_hidden {actual_hidden}"
            f" --gnn_layers {actual_layers}"
            f" --dgr_iter {E2E_ITER}"
            f" --lr {E2E_LR}"
            f" --save_gnn {e2e_gnn}"
            f" --export_warmstart {e2e_warmstart}"
            f" --log_csv {e2e_log_csv}"
            f" --log_every 10"
            f" --device {e2e_device}"
            f" --pattern_level 1"
        )
        ok, dur = run_cmd(cmd, f"E2E [{label_base}]", cwd=DGR_DIR)
        result["e2e_train_time"] = dur
        if not ok:
            log(f"    E2E FAILED")
            # Still report sup results
            result["status"] = "PARTIAL (E2E failed)"
            return result
    else:
        log(f"    E2E model cached: {e2e_gnn}")

    # ── Step 4: DGR with E2E warmstart → CUGR2 ─────────────────────────
    e2e_dgr_npz = os.path.join(DGR_DIR, f"{label_base}_e2e_dgr.npz")
    e2e_label = f"{label_base}_e2e"

    if os.path.isfile(e2e_warmstart) and not os.path.isfile(e2e_dgr_npz):
        data_path = os.path.join(DGR_DIR, f"{target}.pt")
        cmd = (
            f"python3 main_stochastic.py"
            f" --data_path {data_path}"
            f" --warmstart_file {e2e_warmstart}"
            f" --save_target {e2e_dgr_npz}"
            f" --output_name {e2e_label}"
            f" --iter {DGR_ITER} --pattern_level 1 --device {dgr_device}"
        )
        ok, dur = run_cmd(cmd, f"DGR e2e-warmstart [{e2e_label}]", cwd=DGR_DIR)
        result["e2e_dgr_time"] = dur
    elif os.path.isfile(e2e_dgr_npz):
        log(f"    E2E DGR cached")

    # CUGR2 for E2E
    guide = find_guide(e2e_label)
    if guide:
        gr_log = os.path.join(LOG_ROOT, f"{e2e_label}_cugr2.log")
        os.makedirs(LOG_ROOT, exist_ok=True)
        if not os.path.isfile(gr_log) or os.path.getsize(gr_log) == 0:
            metrics, dur = run_cugr2_with_guide(target, e2e_label, guide, gr_log)
            result["e2e_cugr2_time"] = dur
            if metrics:
                result["e2e_wirelength"] = metrics.get("wirelength")
                result["e2e_via_count"] = metrics.get("via_count")
                result["e2e_overflow"] = metrics.get("overflow")
                result["e2e_max_overflow"] = metrics.get("max_overflow")
                diag_dir = snapshot_diagnostics(e2e_label)
                _, dur = generate_heatmap(e2e_label, diag_dir)
                result["heatmap_time"] = dur
        else:
            metrics = parse_cugr2_log(gr_log)
            result["e2e_wirelength"] = metrics.get("wirelength")
            result["e2e_via_count"] = metrics.get("via_count")
            result["e2e_overflow"] = metrics.get("overflow")
            result["e2e_max_overflow"] = metrics.get("max_overflow")

    result["status"] = "OK"
    log(f"    Sup: WL={result['sup_wirelength']} Via={result['sup_via_count']}"
        f" OF={result['sup_overflow']}")
    log(f"    E2E: WL={result['e2e_wirelength']} Via={result['e2e_via_count']}"
        f" OF={result['e2e_overflow']}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Step 1: GNN(64,3) Cross-Benchmark + E2E")
    parser.add_argument("--seeds", type=int, default=3,
                        help="Number of random seeds per target (default: 3)")
    parser.add_argument("--targets", nargs="+", default=None,
                        help="Target benchmarks (default: easy + hard)")
    parser.add_argument("--gnn_device", type=str, default="cuda:0",
                        help="Device for GNN training (default: cuda:0)")
    parser.add_argument("--e2e_device", type=str, default="cuda:1",
                        help="Device for E2E fine-tuning (default: cuda:1)")
    parser.add_argument("--dgr_device", type=str, default="0",
                        help="Device id for DGR (default: 0)")
    args = parser.parse_args()

    os.chdir(DGR_DIR)
    os.makedirs(LOG_ROOT, exist_ok=True)
    os.makedirs(DIAG_ROOT, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    targets = args.targets if args.targets else DEFAULT_TARGETS

    log(f"{'='*60}")
    log(f"  Step 1: GNN(64,3) Cross-Benchmark + E2E")
    log(f"  Targets: {targets}")
    log(f"  Seeds: {args.seeds}")
    log(f"  GNN device: {args.gnn_device}  E2E device: {args.e2e_device}")
    log(f"  GNN: hidden={HIDDEN} layers={LAYERS} epochs={GNN_EPOCHS} lr={GNN_LR}")
    log(f"  E2E: iter={E2E_ITER} lr={E2E_LR}")
    log(f"{'='*60}")

    # ── Step 0: Ensure all graphs + teachers exist ──────────────────────
    log(f"\nStep 0: Building graphs + teachers for all {len(ALL_BENCHES)} benchmarks...")
    all_graphs = {}
    all_teachers = {}
    for bench in ALL_BENCHES:
        pt_path = os.path.join(DGR_DIR, f"{bench}.pt")
        if not os.path.isfile(pt_path):
            log(f"  SKIP {bench} — no .pt file")
            continue
        g = ensure_graph(bench)
        if g:
            all_graphs[bench] = g
        t = ensure_teacher(bench, device=args.dgr_device)
        if t:
            all_teachers[bench] = t

    log(f"  Graphs: {len(all_graphs)}/{len(ALL_BENCHES)}")
    log(f"  Teachers: {len(all_teachers)}/{len(ALL_BENCHES)}")

    # ── Run targets × seeds ─────────────────────────────────────────────
    rows = []
    t_start = time.time()

    for target in targets:
        if target not in all_graphs or target not in all_teachers:
            log(f"\nSKIP target {target} — missing graph or teacher")
            continue

        log(f"\n{'#'*60}")
        log(f"  TARGET: {target}")
        log(f"{'#'*60}")

        for seed in range(args.seeds):
            result = run_cross_e2e_one(
                target, seed, all_graphs, all_teachers,
                gnn_device=args.gnn_device,
                e2e_device=args.e2e_device,
                dgr_device=args.dgr_device,
            )
            rows.append(result)
            sys.stdout.flush()

    total_time = time.time() - t_start

    # ── Summary ─────────────────────────────────────────────────────────
    columns = [
        "label", "benchmark", "seed", "hidden", "layers",
        "sup_wirelength", "sup_via_count", "sup_overflow", "sup_max_overflow",
        "e2e_wirelength", "e2e_via_count", "e2e_overflow", "e2e_max_overflow",
        "gnn_train_time", "e2e_train_time",
        "sup_dgr_time", "sup_cugr2_time",
        "e2e_dgr_time", "e2e_cugr2_time",
        "heatmap_time", "status",
    ]
    summary_path = os.path.join(
        DGR_DIR, "experiments", "step1_cross_e2e_64_3_summary.tsv")
    write_summary_tsv(rows, columns, summary_path)

    log(f"\n{'='*60}")
    log(f"  GNN(64,3) Cross-Benchmark + E2E — SUMMARY")
    log(f"{'='*60}")
    print_summary_tsv(summary_path)
    log(f"Total wall time: {total_time:.0f}s ({total_time/60:.1f} min)")
    log(f"{'='*60}")


if __name__ == "__main__":
    main()
