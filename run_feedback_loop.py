#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepDGR Complete Pipeline

Steps:
  0. Rebuild graph (with reverse edges fix)
  1. Run DGR from scratch (baseline) -> teacher targets
  2. Train GNN supervised (KL loss) -> warm-start logits
  3. Run DGR with warm-start -> compare to baseline

Goal: DGR reaches same quality in ~200 iter with warm-start
      vs ~2000 iter without.
"""
import os
import sys
import time


DGR_DIR = "/home/chiungct/Differentiable-Global-Router"
DGR_DATA = f"{DGR_DIR}/cu-gr-2/run/ispd18_test5_metal5.pt"
GRAPH_FILE = "ispd18_test5_metal5_graph.pt"
TEACHER_FILE = "teacher_probs.npz"
WARMSTART_FILE = "gnn_warmstart.npz"
MODEL_FILE = "gnn_model.pth"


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
    # Clean
    for f in [GRAPH_FILE, TEACHER_FILE, WARMSTART_FILE, MODEL_FILE]:
        if os.path.exists(f):
            os.remove(f)

    # ============================================================
    # STEP 0: Rebuild graph with reverse edges
    # ============================================================
    print("\n" + "#"*70)
    print("  STEP 0: REBUILD GRAPH (with grid->candidate reverse edges)")
    print("#"*70)

    run(f"python3 deepdgr_graph_from_dgr.py "
        f"--data_path {DGR_DATA} "
        f"--dgr_dir {DGR_DIR} "
        f"--output {GRAPH_FILE} "
        f"--pattern_level 1",
        "Step 0: Build Graph")

    # ============================================================
    # STEP 1: Baseline DGR (random init)
    # ============================================================
    print("\n" + "#"*70)
    print("  STEP 1: BASELINE DGR (random init, 2000 iter)")
    print("  Purpose: Generate teacher targets for GNN")
    print("#"*70)

    run(f"python3 main_stochastic.py "
        f"--data_path {DGR_DATA} "
        f"--warmstart_file __nonexistent__ "
        f"--save_target {TEACHER_FILE} "
        f"--output_name baseline "
        f"--pattern_level 1",
        "Step 1: DGR Baseline")

    if not os.path.exists(TEACHER_FILE):
        print("[Pipeline] ERROR: Teacher file not generated!")
        sys.exit(1)

    # ============================================================
    # STEP 2: Train GNN (supervised, 500 epochs)
    # ============================================================
    print("\n" + "#"*70)
    print("  STEP 2: SUPERVISED GNN TRAINING (500 epochs)")
    print("  KL loss should decrease steadily")
    print("  Subnet accuracy should increase")
    print("#"*70)

    run(f"python3 deepdgr_gnn_aligned.py "
        f"--graph_path {GRAPH_FILE} "
        f"--target_path {TEACHER_FILE} "
        f"--mode supervised "
        f"--epochs 500 "
        f"--lr 0.003 "
        f"--hidden 64 "
        f"--layers 3 "
        f"--export_dgr {WARMSTART_FILE} "
        f"--save_model {MODEL_FILE} "
        f"--device cuda:0 "
        f"--log_every 10",
        "Step 2: GNN Supervised Training")

    # ============================================================
    # STEP 3: DGR with GNN warm-start
    # ============================================================
    print("\n" + "#"*70)
    print("  STEP 3: DGR WITH GNN WARM-START")
    print("  Compare overflow curve vs baseline")
    print("#"*70)

    run(f"python3 main_stochastic.py "
        f"--data_path {DGR_DATA} "
        f"--warmstart_file {WARMSTART_FILE} "
        f"--save_target warmstart_result.npz "
        f"--output_name warmstart "
        f"--pattern_level 1",
        "Step 3: DGR with Warm-Start")

    print(f"\n{'='*70}")
    print("[Pipeline] COMPLETE!")
    print("Compare results:")
    print("  Baseline:   CUGR2_guide/*_baseline.txt")
    print("  Warm-start: CUGR2_guide/*_warmstart.txt")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()