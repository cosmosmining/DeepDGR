#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepDGR Congestion Prediction Pipeline -- Run ALL benchmarks

For each benchmark, runs:
  Step 0: Build graph          (skip if *_graph.pt exists)
  Step 1: DGR baseline/teacher (skip if *_teacher.npz exists)
  Step 2: Extract overflow labels from teacher
  Step 3: Train congestion predictor (loads pretrained GNN backbone)
  Step 4: Predict + save heatmap HTML

Usage:
    cd /home/chiungct/Differentiable-Global-Router
    python3 run_all_congestion.py
"""
import os
import sys
import glob
import time


DGR_DIR  = "/home/chiungct/Differentiable-Global-Router"
DATA_DIR = f"{DGR_DIR}/cu-gr-2/run"

# ── Congestion predictor config ───────────────────────────────────────────────
CONG_HIDDEN         = 32     # must match the pretrained GNN backbone
CONG_LAYERS         = 4      # prediction head layers (can be deeper than backbone)
CONG_EPOCHS         = 500
CONG_LR             = 5e-4
CONG_OVERFLOW_WEIGHT = 10.0  # extra weight on overflowed edges in MSE loss
CONG_FREEZE_EPOCHS  = 100    # freeze backbone for first N epochs, then unfreeze
CONG_DEVICE         = "cuda:4"

# ── Supervised GNN backbone to load (produced by run_all_benchmarks.py) ───────
# These must match what run_all_benchmarks.py used
SUP_HIDDEN  = 32
SUP_LAYERS  = 2

# ── Benchmarks to skip ────────────────────────────────────────────────────────
SKIP = []


def run(cmd, name):
    print(f"\n{'='*70}")
    print(f"[Pipeline] {name}")
    print(f"CMD: {cmd}")
    print(f"{'='*70}\n")
    t = time.time()
    ret = os.system(cmd)
    dur = time.time() - t
    if ret != 0:
        print(f"\n[Pipeline] FAILED: {name}  (exit code {ret})")
        return False, dur
    print(f"[Pipeline] {name} done ({dur:.1f}s)")
    return True, dur


def run_benchmark(bname, data_path):
    print(f"\n{'#'*70}")
    print(f"  BENCHMARK: {bname}")
    print(f"  Data: {data_path}")
    print(f"{'#'*70}")

    # File paths
    graph_file      = f"{bname}_graph.pt"
    teacher_file    = f"{bname}_teacher.npz"
    labels_file     = f"{bname}_overflow_labels.npz"
    pretrained_gnn  = f"{bname}_h{SUP_HIDDEN}_l{SUP_LAYERS}_model.pth"
    cong_model_file = f"{bname}_congestion_model.pth"
    cong_log        = f"{bname}_congestion_log.csv"
    cong_html       = f"{bname}_congestion_heatmap.html"

    results = {}
    t_total = time.time()

    # ── Step 0: Build graph ───────────────────────────────────────────────────
    if not os.path.exists(graph_file):
        ok, dur = run(
            f"python3 deepdgr_graph_from_dgr.py"
            f" --data_path {data_path}"
            f" --dgr_dir {DGR_DIR}"
            f" --output {graph_file}"
            f" --pattern_level 1",
            f"[{bname}] Step 0: Build Graph")
        if not ok:
            return None
        results['graph_time'] = dur
    else:
        print(f"  [SKIP] Graph already exists: {graph_file}")
        results['graph_time'] = 0

    # ── Step 1: DGR baseline → teacher ───────────────────────────────────────
    if not os.path.exists(teacher_file):
        ok, dur = run(
            f"python3 main_stochastic.py"
            f" --data_path {data_path}"
            f" --warmstart_file __nonexistent__"
            f" --save_target {teacher_file}"
            f" --output_name {bname}_baseline"
            f" --pattern_level 1",
            f"[{bname}] Step 1: DGR Baseline (teacher)")
        if not ok:
            return None
        results['baseline_time'] = dur
    else:
        print(f"  [SKIP] Teacher already exists: {teacher_file}")
        results['baseline_time'] = 0

    # ── Step 2: Extract overflow labels ──────────────────────────────────────
    if not os.path.exists(labels_file):
        ok, dur = run(
            f"python3 deepdgr_congestion_pred.py extract_labels"
            f" --data_path {data_path}"
            f" --graph_path {graph_file}"
            f" --teacher_path {teacher_file}"
            f" --dgr_dir {DGR_DIR}"
            f" --pattern_level 1"
            f" --output {labels_file}",
            f"[{bname}] Step 2: Extract Overflow Labels")
        if not ok:
            return None
        results['labels_time'] = dur
    else:
        print(f"  [SKIP] Labels already exist: {labels_file}")
        results['labels_time'] = 0

    # ── Step 3: Train congestion predictor ───────────────────────────────────
    # Build the train command — load pretrained GNN backbone if available
    train_cmd = (
        f"python3 deepdgr_congestion_pred.py train"
        f" --graph_path {graph_file}"
        f" --labels_path {labels_file}"
        f" --hidden {CONG_HIDDEN}"
        f" --layers {CONG_LAYERS}"
        f" --epochs {CONG_EPOCHS}"
        f" --lr {CONG_LR}"
        f" --overflow_weight {CONG_OVERFLOW_WEIGHT}"
        f" --freeze_epochs {CONG_FREEZE_EPOCHS}"
        f" --device {CONG_DEVICE}"
        f" --save_model {cong_model_file}"
        f" --log_csv {cong_log}"
        f" --log_every 20"
    )
    if os.path.exists(pretrained_gnn):
        train_cmd += f" --pretrained_gnn {pretrained_gnn} --freeze_backbone"
        print(f"  Pretrained backbone found: {pretrained_gnn} (will freeze for {CONG_FREEZE_EPOCHS} epochs)")
    else:
        print(f"  No pretrained backbone found ({pretrained_gnn}) — training from scratch")
        print(f"  Tip: run run_all_benchmarks.py first to get a pretrained GNN backbone")

    ok, dur = run(
        train_cmd,
        f"[{bname}] Step 3: Train Congestion Predictor "
        f"(h{CONG_HIDDEN} layers={CONG_LAYERS} epochs={CONG_EPOCHS})")
    if not ok:
        return None
    results['train_time'] = dur

    # ── Step 4: Predict + visualize ──────────────────────────────────────────
    ok, dur = run(
        f"python3 deepdgr_congestion_pred.py predict"
        f" --graph_path {graph_file}"
        f" --load_model {cong_model_file}"
        f" --data_path {data_path}"
        f" --teacher_path {teacher_file}"
        f" --dgr_dir {DGR_DIR}"
        f" --device {CONG_DEVICE}"
        f" --output_html {cong_html}",
        f"[{bname}] Step 4: Predict + Visualize Congestion")
    if not ok:
        return None
    results['predict_time'] = dur

    results['total_time'] = time.time() - t_total
    return results


def main():
    os.chdir(DGR_DIR)

    # Find all benchmark .pt files
    pt_files = sorted(glob.glob(f"{DATA_DIR}/*_metal5.pt"))
    if not pt_files:
        pt_files = sorted(glob.glob(f"{DATA_DIR}/**/*_metal5.pt", recursive=True))

    if not pt_files:
        print(f"No *_metal5.pt files found in {DATA_DIR}")
        sys.exit(1)

    benchmarks = []
    for pt in pt_files:
        name = os.path.basename(pt).replace('.pt', '')
        if name in SKIP:
            print(f"  Skipping: {name}")
            continue
        benchmarks.append((name, pt))

    print(f"\n{'='*70}")
    print(f"  DeepDGR Congestion Prediction Pipeline  —  {len(benchmarks)} benchmark(s)")
    print(f"{'='*70}")
    for i, (name, _) in enumerate(benchmarks):
        print(f"  {i+1}. {name}")
    print(f"\n  Congestion predictor config:")
    print(f"    hidden          = {CONG_HIDDEN}")
    print(f"    layers          = {CONG_LAYERS}")
    print(f"    epochs          = {CONG_EPOCHS}")
    print(f"    lr              = {CONG_LR}")
    print(f"    overflow_weight = {CONG_OVERFLOW_WEIGHT}")
    print(f"    freeze_epochs   = {CONG_FREEZE_EPOCHS}")
    print(f"    device          = {CONG_DEVICE}")
    print(f"    backbone        = h{SUP_HIDDEN}_l{SUP_LAYERS}_model.pth (if exists)")
    print(f"\n  Output files per benchmark:")
    print(f"    *_overflow_labels.npz      <- per-edge overflow ground truth")
    print(f"    *_congestion_model.pth     <- trained congestion predictor")
    print(f"    *_congestion_log.csv       <- per-epoch training log")
    print(f"    *_congestion_heatmap.html  <- interactive predicted vs actual heatmap")
    print(f"{'='*70}\n")

    all_results = {}
    t_start = time.time()

    for i, (name, path) in enumerate(benchmarks):
        print(f"\n{'*'*70}")
        print(f"  [{i+1}/{len(benchmarks)}]  {name}")
        print(f"{'*'*70}")
        result = run_benchmark(name, path)
        if result:
            all_results[name] = result
            print(f"\n  [{name}] DONE in {result['total_time']:.1f}s")
        else:
            all_results[name] = {'status': 'FAILED'}
            print(f"\n  [{name}] FAILED")

    # ── Summary ───────────────────────────────────────────────────────────────
    total_time = time.time() - t_start
    print(f"\n\n{'='*70}")
    print(f"  SUMMARY — Congestion Prediction Pipeline")
    print(f"{'='*70}")
    print(f"  {'Benchmark':<35s} {'Labels':>7s} {'Train':>7s} {'Predict':>8s} {'Total':>8s}")
    print(f"  {'-'*35} {'-'*7} {'-'*7} {'-'*8} {'-'*8}")
    for name, r in all_results.items():
        if r.get('status') == 'FAILED':
            print(f"  {name:<35s}  FAILED")
            continue
        lbl  = r.get('labels_time',  0)
        trn  = r.get('train_time',   float('nan'))
        pred = r.get('predict_time', float('nan'))
        tot  = r.get('total_time',   float('nan'))
        print(f"  {name:<35s} {lbl:>6.0f}s {trn:>6.0f}s {pred:>7.0f}s {tot:>7.0f}s")

    print(f"\n  Total wall time: {total_time:.0f}s  ({total_time/60:.1f} min)")
    print(f"  HTML heatmaps: open *_congestion_heatmap.html in your browser")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
