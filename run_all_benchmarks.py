#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepDGR Pipeline -- Run ALL benchmarks

Finds all *_metal5.pt files in cu-gr-2/run/ and runs the full pipeline
(graph build -> baseline DGR -> GNN train -> warm-start DGR) on each.
Sweeps over hidden=[32, 64] with layers=2.

Usage:
    cd /home/chiungct/Differentiable-Global-Router
    python3 run_all_benchmarks.py
"""
import os
import sys
import glob
import time


DGR_DIR = "/home/chiungct/Differentiable-Global-Router"
DATA_DIR = f"{DGR_DIR}/cu-gr-2/run"
GNN_EPOCHS = 5000
DEVICE = "cuda:1"   # changed from cuda:0 (busy) to cuda:1

# Sweep configurations: (hidden_size, num_layers)
GNN_CONFIGS = [
    (32, 2),
]


def run(cmd, name):
    print(f"\n{'='*70}")
    print(f"[Pipeline] {name}")
    print(f"CMD: {cmd}")
    print(f"{'='*70}\n")
    t = time.time()
    ret = os.system(cmd)
    dur = time.time() - t
    if ret != 0:
        print(f"\n[Pipeline] FAILED: {name}. Exit code: {ret}")
        return False, dur
    print(f"[Pipeline] {name} done ({dur:.1f}s)")
    return True, dur


def run_benchmark(benchmark_name, data_path):
    """Run full pipeline for one benchmark, sweeping over GNN configs."""
    print(f"\n{'#'*70}")
    print(f"  BENCHMARK: {benchmark_name}")
    print(f"  Data: {data_path}")
    print(f"  GNN configs: {GNN_CONFIGS}")
    print(f"{'#'*70}")

    # Output files shared across configs
    graph_file = f"{benchmark_name}_graph.pt"
    teacher_file = f"{benchmark_name}_teacher.npz"

    results = {}
    t_total = time.time()

    # --- Step 0: Build graph (shared) ---
    if not os.path.exists(graph_file):
        ok, dur = run(
            f"python3 deepdgr_graph_from_dgr.py "
            f"--data_path {data_path} "
            f"--dgr_dir {DGR_DIR} "
            f"--output {graph_file} "
            f"--pattern_level 1",
            f"[{benchmark_name}] Step 0: Build Graph")
        if not ok:
            return None
        results['graph_time'] = dur
    else:
        print(f"  Graph {graph_file} already exists, skipping rebuild.")
        results['graph_time'] = 0

    # --- Step 1: Baseline DGR (shared) ---
    if not os.path.exists(teacher_file):
        ok, dur = run(
            f"python3 main_stochastic.py "
            f"--data_path {data_path} "
            f"--warmstart_file __nonexistent__ "
            f"--save_target {teacher_file} "
            f"--output_name {benchmark_name}_baseline "
            f"--pattern_level 1",
            f"[{benchmark_name}] Step 1: DGR Baseline")
        if not ok:
            return None
        results['baseline_time'] = dur
    else:
        print(f"  Teacher {teacher_file} already exists, skipping baseline.")
        results['baseline_time'] = 0

    # --- Steps 2 & 3: GNN train + warm-start DGR for each config ---
    results['configs'] = {}

    for (hidden, layers) in GNN_CONFIGS:
        cfg_tag = f"h{hidden}_l{layers}"
        print(f"\n  {'~'*60}")
        print(f"  Config: hidden={hidden}, layers={layers}  [{cfg_tag}]")
        print(f"  {'~'*60}")

        warmstart_file   = f"{benchmark_name}_{cfg_tag}_warmstart.npz"
        model_file       = f"{benchmark_name}_{cfg_tag}_model.pth"
        warmstart_result = f"{benchmark_name}_{cfg_tag}_warmstart_result.npz"

        cfg_results = {}

        # Step 2: Train GNN
        ok, dur = run(
            f"python3 deepdgr_gnn_aligned.py "
            f"--graph_path {graph_file} "
            f"--target_path {teacher_file} "
            f"--mode supervised "
            f"--epochs {GNN_EPOCHS} "
            f"--lr 0.003 "
            f"--hidden {hidden} "
            f"--layers {layers} "
            f"--export_dgr {warmstart_file} "
            f"--save_model {model_file} "
            f"--device {DEVICE} "
            f"--log_every 50",
            f"[{benchmark_name}][{cfg_tag}] Step 2: GNN Training ({GNN_EPOCHS} epochs)")
        if not ok:
            cfg_results['status'] = 'FAILED'
            results['configs'][cfg_tag] = cfg_results
            continue
        cfg_results['gnn_time'] = dur

        # Step 3: DGR with warm-start
        ok, dur = run(
            f"python3 main_stochastic.py "
            f"--data_path {data_path} "
            f"--warmstart_file {warmstart_file} "
            f"--save_target {warmstart_result} "
            f"--output_name {benchmark_name}_{cfg_tag}_warmstart "
            f"--pattern_level 1",
            f"[{benchmark_name}][{cfg_tag}] Step 3: DGR with Warm-Start")
        if not ok:
            cfg_results['status'] = 'FAILED'
            results['configs'][cfg_tag] = cfg_results
            continue
        cfg_results['warmstart_time'] = dur

        results['configs'][cfg_tag] = cfg_results

    results['total_time'] = time.time() - t_total
    return results


def main():
    os.chdir(DGR_DIR)

    # Find all benchmark .pt files
    pt_files = sorted(glob.glob(f"{DATA_DIR}/*_metal5.pt"))
    if not pt_files:
        pt_files = sorted(glob.glob(f"{DATA_DIR}/*_metal5/*_metal5.pt"))
    if not pt_files:
        pt_files = sorted(glob.glob(f"{DATA_DIR}/**/*.pt", recursive=True))

    if not pt_files:
        print(f"No .pt files found in {DATA_DIR} or subdirectories")
        for item in sorted(os.listdir(DATA_DIR)):
            print(f"  {item}")
        sys.exit(1)

    print(f"\n  Found {len(pt_files)} .pt files:")
    for pt in pt_files:
        print(f"    {pt}")

    # SKIP list is now empty — test5 included
    SKIP = []

    benchmarks = []
    for pt in pt_files:
        name = os.path.basename(pt).replace('.pt', '')
        if name in SKIP:
            print(f"  Skipping: {name}")
            continue
        benchmarks.append((name, pt))

    print(f"\n{'='*70}")
    print(f"  DeepDGR: Running {len(benchmarks)} benchmarks x {len(GNN_CONFIGS)} configs")
    print(f"{'='*70}")
    for i, (name, path) in enumerate(benchmarks):
        print(f"  {i+1}. {name}  ({path})")
    print(f"\n  GNN configs (hidden, layers):")
    for cfg in GNN_CONFIGS:
        print(f"    hidden={cfg[0]}, layers={cfg[1]}")
    print(f"  GNN epochs: {GNN_EPOCHS}")
    print(f"  Device: {DEVICE}")
    print(f"{'='*70}\n")

    all_results = {}
    t_start = time.time()

    for i, (name, path) in enumerate(benchmarks):
        print(f"\n\n{'*'*70}")
        print(f"  [{i+1}/{len(benchmarks)}] Starting {name}")
        print(f"{'*'*70}")

        result = run_benchmark(name, path)
        if result is not None:
            all_results[name] = result
            print(f"\n  [{name}] DONE in {result['total_time']:.1f}s")
        else:
            print(f"\n  [{name}] FAILED")
            all_results[name] = {'status': 'FAILED'}

    # ---- Summary ----
    total_time = time.time() - t_start
    cfg_tags = [f"h{h}_l{l}" for (h, l) in GNN_CONFIGS]

    print(f"\n\n{'='*70}")
    print(f"  SUMMARY: All Benchmarks")
    print(f"{'='*70}")

    header = f"  {'Benchmark':<30s} {'Graph':>7s} {'Baseline':>9s}"
    for tag in cfg_tags:
        header += f"  {tag+' GNN':>10s} {tag+' WS':>10s}"
    header += f"  {'Total':>9s}"
    print(header)
    print(f"  {'-'*30} {'-'*7} {'-'*9}" + f"  {'-'*10} {'-'*10}" * len(cfg_tags) + f"  {'-'*9}")

    for name, r in all_results.items():
        if 'status' in r and r['status'] == 'FAILED':
            print(f"  {name:<30s} {'FAILED':>30s}")
            continue
        row = f"  {name:<30s} {r['graph_time']:>6.0f}s {r['baseline_time']:>8.0f}s"
        for tag in cfg_tags:
            cfg_r = r.get('configs', {}).get(tag, {})
            if 'status' in cfg_r and cfg_r['status'] == 'FAILED':
                row += f"  {'FAIL':>10s} {'FAIL':>10s}"
            else:
                gnn_t = cfg_r.get('gnn_time', float('nan'))
                ws_t  = cfg_r.get('warmstart_time', float('nan'))
                row += f"  {gnn_t:>9.0f}s {ws_t:>9.0f}s"
        row += f"  {r['total_time']:>8.0f}s"
        print(row)

    print(f"\n  Total wall time: {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"\n  Output files per benchmark per config:")
    print(f"    *_h32_l2_warmstart_result.npz  -> warm-start DGR result")
    print(f"    *_h32_l2_model.pth             -> trained GNN weights")
    print(f"    *_graph.pt                     -> shared graph (already exists)")
    print(f"    *_teacher.npz                  -> shared baseline (already exists)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()