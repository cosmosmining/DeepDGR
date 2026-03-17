#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepDGR Pipeline -- Run one benchmark at a time

Usage:
    cd /home/chiungct/Differentiable-Global-Router

    # List available benchmarks:
    python3 run_pipeline.py --list

    # Run a specific benchmark:
    python3 run_pipeline.py ispd18_test8_metal5
    python3 run_pipeline.py ispd19_test7_metal5
    python3 run_pipeline.py ispd18_test10_metal5
"""
import os
import sys
import glob
import time
import argparse


DGR_DIR = "/home/chiungct/Differentiable-Global-Router"
DATA_DIR = f"{DGR_DIR}/cu-gr-2/run"
GNN_EPOCHS = 5000
DEVICE = "cuda:0"


def find_benchmarks():
    """Find all available benchmark .pt files."""
    patterns = [
        f"{DATA_DIR}/*_metal5.pt",
        f"{DATA_DIR}/*_metal5/*_metal5.pt",
        f"{DATA_DIR}/**/*.pt",
    ]
    pt_files = []
    for pat in patterns:
        pt_files = sorted(glob.glob(pat, recursive=True))
        if pt_files:
            break
    return pt_files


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
        sys.exit(ret)
    print(f"[Pipeline] {name} done ({dur:.1f}s)")


def main():
    parser = argparse.ArgumentParser(description="Run DeepDGR pipeline on one benchmark")
    parser.add_argument('benchmark', nargs='?', default=None, help="Benchmark name, e.g. ispd18_test8_metal5")
    parser.add_argument('--list', action='store_true', help="List available benchmarks")
    parser.add_argument('--epochs', type=int, default=GNN_EPOCHS)
    parser.add_argument('--device', type=str, default=DEVICE)
    args = parser.parse_args()

    os.chdir(DGR_DIR)
    pt_files = find_benchmarks()

    # Build name -> path mapping
    available = {}
    for pt in pt_files:
        name = os.path.basename(pt).replace('.pt', '')
        available[name] = pt

    if args.list or args.benchmark is None:
        print(f"\nAvailable benchmarks in {DATA_DIR}:")
        for name, path in sorted(available.items()):
            print(f"  {name:<30s}  {path}")
        print(f"\nUsage: python3 run_pipeline.py <benchmark_name>")
        print(f"Example: python3 run_pipeline.py ispd18_test8_metal5")
        return

    bench = args.benchmark
    if bench not in available:
        print(f"ERROR: '{bench}' not found.")
        print(f"Available: {', '.join(sorted(available.keys()))}")
        sys.exit(1)

    data_path = available[bench]
    graph_file = f"{bench}_graph.pt"
    teacher_file = f"{bench}_teacher.npz"
    warmstart_file = f"{bench}_warmstart.npz"
    model_file = f"{bench}_model.pth"

    print(f"\n{'#'*70}")
    print(f"  BENCHMARK: {bench}")
    print(f"  Data: {data_path}")
    print(f"  GNN epochs: {args.epochs}")
    print(f"  Device: {args.device}")
    print(f"{'#'*70}")

    t_total = time.time()

    # Step 0: Build graph
    if not os.path.exists(graph_file):
        run(f"python3 deepdgr_graph_from_dgr.py "
            f"--data_path {data_path} "
            f"--dgr_dir {DGR_DIR} "
            f"--output {graph_file} "
            f"--pattern_level 1",
            "Step 0: Build Graph")
    else:
        print(f"\n  Graph {graph_file} exists, skipping.")

    # Step 1: Baseline DGR
    if not os.path.exists(teacher_file):
        run(f"python3 main_stochastic.py "
            f"--data_path {data_path} "
            f"--warmstart_file __nonexistent__ "
            f"--save_target {teacher_file} "
            f"--output_name {bench}_baseline "
            f"--pattern_level 1",
            "Step 1: DGR Baseline")
    else:
        print(f"\n  Teacher {teacher_file} exists, skipping.")

    # Step 2: Train GNN
    run(f"python3 deepdgr_gnn_aligned.py "
        f"--graph_path {graph_file} "
        f"--target_path {teacher_file} "
        f"--mode supervised "
        f"--epochs {args.epochs} "
        f"--lr 0.003 "
        f"--hidden 64 "
        f"--layers 3 "
        f"--export_dgr {warmstart_file} "
        f"--save_model {model_file} "
        f"--device {args.device} "
        f"--log_every 50",
        f"Step 2: GNN Training ({args.epochs} epochs)")

    # Step 3: DGR with warm-start
    run(f"python3 main_stochastic.py "
        f"--data_path {data_path} "
        f"--warmstart_file {warmstart_file} "
        f"--save_target {bench}_warmstart_result.npz "
        f"--output_name {bench}_warmstart "
        f"--pattern_level 1",
        "Step 3: DGR with Warm-Start")

    print(f"\n{'='*70}")
    print(f"  DONE: {bench} ({time.time()-t_total:.0f}s)")
    print(f"  Baseline:   CUGR2_guide/*_{bench}_baseline.txt")
    print(f"  Warm-start: CUGR2_guide/*_{bench}_warmstart.txt")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
